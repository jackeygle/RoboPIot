"""Standalone LaST-R1 inference for LIBERO, without veRL, Ray or FSDP.

The preprocessing, grouped latent reasoning and action decoding are ported
line for line from the authors' validation path:
  vendor_dl/LaST-R1/verl/workers/rollout/rob_rollout.py
    RobHFRollout.process_input            -> LastR1Policy._batch_inputs
    RobHFRollout._generate_one_step_qwen_oft -> LastR1Policy._forward
with the configuration of scripts/run_libero_rl_training.sh in VAL_ONLY mode
(greedy decoding, latent_group_mode='first'). The value head is not evaluated
because it does not influence actions.

Requires the authors' transformers fork on PYTHONPATH (see sbatch/last_r1_eval.sbatch).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TVF


@dataclass
class LastR1Config:
    # Values from scripts/run_libero_rl_training.sh (libero_object)
    max_prompt_length: int = 95
    image_size: int = 256
    center_crop: bool = True
    action_token_len: int = 7
    action_chunks_len: int = 8
    latent_length: int = 8
    latent_end_num: int = 4
    latent_bind: int = 0
    latent_group_mode: str = "first"
    attn_mode: str = "causal"
    need_to_sub: int = 3


def center_crop_image(img: Image.Image) -> Image.Image:
    width, height = img.size
    crop_scale = 0.9
    crop_h = int(height * crop_scale)
    crop_w = int(width * crop_scale)
    img = TVF.center_crop(img, [crop_h, crop_w])
    img = TVF.resize(img, [height, width])
    return img


class ActionTokenizer:
    """Decode-only port of verl/workers/actor/action_tokenizer.py."""

    def __init__(self, tokenizer, need_to_sub: int = 0, bins: int = 256, min_action: int = -1, max_action: int = 1):
        self.bins = np.linspace(min_action, max_action, bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0
        self.my_vocab_size = len(tokenizer) - need_to_sub

    def decode_token_ids_to_actions(self, action_token_ids: np.ndarray) -> np.ndarray:
        discretized = self.my_vocab_size - action_token_ids
        discretized = np.clip(discretized - 1, a_min=0, a_max=self.bin_centers.shape[0] - 1)
        return self.bin_centers[discretized]


def normalize_gripper_action(action: np.ndarray, binarize: bool = True) -> np.ndarray:
    out = action.copy()
    out[..., -1] = 2 * out[..., -1] - 1
    if binarize:
        out[..., -1] = np.sign(out[..., -1])
    return out


def invert_gripper_action(action: np.ndarray) -> np.ndarray:
    out = action.copy()
    out[..., -1] = out[..., -1] * -1.0
    return out


def to_env_action(a: np.ndarray) -> np.ndarray:
    """Model action (gripper in {0,1}) -> LIBERO action (gripper -1 open, +1 close)."""
    return invert_gripper_action(normalize_gripper_action(a, binarize=True))


class LastR1Policy:
    def __init__(self, checkpoint: str | Path, device: str = "cuda", cfg: LastR1Config | None = None,
                 dtype: str = "auto"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.cfg = cfg or LastR1Config()
        self.device = torch.device(device)
        checkpoint = str(checkpoint)
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        tok = self.processor.tokenizer
        missing = [f"<action_{i}>" for i in range(256) if f"<action_{i}>" not in tok.vocab]
        if missing:
            raise RuntimeError(f"checkpoint tokenizer lacks {len(missing)} action tokens")
        if dtype == "auto":  # V100 has no native bf16: fall back to fp16 there (validate before trusting it)
            dtype = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
        self.dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint, dtype=self.dtype, local_files_only=True
        ).to(self.device).eval()
        self.action_tokenizer = ActionTokenizer(tok, need_to_sub=self.cfg.need_to_sub)
        self.action_0_id = tok.vocab["<action_0>"]
        self.latent_start_id = tok.vocab["<latent_start>"]
        self.latent_end_id = tok.vocab["<latent_end>"]
        self.latent_pad_id = tok.vocab["<latent_pad>"]
        self.pad_id = tok.pad_token_id
        self.G = self.cfg.latent_length // self.cfg.latent_end_num
        stats = json.loads((Path(checkpoint) / "statistics.json").read_text())
        stats = stats[next(iter(stats))]
        self.action_mask = np.array(stats["action"]["mask"])
        self.action_min = np.array(stats["action"]["q01"])
        self.action_max = np.array(stats["action"]["q99"])
        self.checkpoint = checkpoint

    # ---- process_input (ported) ----
    def _batch_inputs(self, images: list[np.ndarray], instructions: list[str]) -> dict:
        cfg = self.cfg
        input_ids_list, pixel_list, thw_list = [], [], []
        for img_arr, text in zip(images, instructions, strict=True):
            image = Image.fromarray(img_arr).convert("RGB")
            if cfg.center_crop:
                image = center_crop_image(image)
            messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
            prep = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
            input_ids_list.append(prep.input_ids[0].to(self.device))
            pixel_list.append(prep.pixel_values.to(self.device))
            thw_list.append(prep.image_grid_thw[0].to(self.device))

        max_prompt_len = max(max(ids.size(0) for ids in input_ids_list), cfg.max_prompt_length)
        action_token_num = cfg.action_chunks_len * cfg.action_token_len
        group_tokens = [self.latent_pad_id] * self.G + [self.latent_end_id]
        tail = [self.latent_start_id] + group_tokens * cfg.latent_end_num + [self.action_0_id] * action_token_num
        tail_t = torch.tensor(tail, dtype=torch.long, device=self.device)
        total_len = max_prompt_len + tail_t.size(0)
        B = len(images)
        ids = torch.full((B, total_len), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros(B, total_len, dtype=torch.long, device=self.device)
        for i, x in enumerate(input_ids_list):
            n = x.size(0)
            ids[i, max_prompt_len - n:max_prompt_len] = x
            mask[i, max_prompt_len - n:max_prompt_len] = 1
            ids[i, max_prompt_len:] = tail_t
            mask[i, max_prompt_len:] = 1
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "pixel_values": torch.stack([p.to(self.dtype) for p in pixel_list], dim=0),
            "image_grid_thw": torch.stack(thw_list, dim=0),
            "prompt_lengths": [x.size(0) for x in input_ids_list],
        }

    # ---- _generate_one_step_qwen_oft, greedy branch (ported) ----
    @torch.no_grad()
    def _forward(self, batch: dict) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        idx, attention_mask = batch["input_ids"], batch["attention_mask"]
        pixel_values, image_grid_thw = batch["pixel_values"], batch["image_grid_thw"]
        action_token_num = cfg.action_chunks_len * cfg.action_token_len
        device = idx.device
        B = idx.shape[0]
        L, G, max_groups = cfg.latent_length, self.G, cfg.latent_end_num
        m = self.model
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            body_len = max_groups * (G + 1)
            prompt_start_len = idx.shape[1] - body_len - action_token_num
            prefill_mask = attention_mask[:, :prompt_start_len]
            out = m.model(
                input_ids=idx[:, :prompt_start_len], pixel_values=pixel_values, attention_mask=prefill_mask,
                image_grid_thw=image_grid_thw, return_dict=True, action_length=0, use_cache=True,
                attn_mode=cfg.attn_mode,
            )
            pkv = out.past_key_values
            prefill_len = pkv.get_seq_length()
            past_length = prefill_len
            prev = out.last_hidden_state[:, -1, :]
            D = prev.shape[-1]
            end_embed = m.language_model.get_input_embeddings()(
                torch.tensor([[self.latent_end_id]], device=device, dtype=torch.long)
            ).to(dtype=prev.dtype).expand(B, 1, -1)
            cur_attention = prefill_mask.clone()
            end_logits = []

            def ar_step(embeds, cur_attention, past_length, pkv):
                cur_attention = torch.cat([cur_attention, torch.ones(B, 1, device=device, dtype=cur_attention.dtype)], dim=1)
                cache_position = torch.arange(past_length, past_length + 1, device=device, dtype=torch.long)
                o = m.model(
                    inputs_embeds=embeds, pixel_values=None, image_grid_thw=None, attention_mask=cur_attention,
                    cache_position=cache_position, return_dict=True, action_length=0, use_cache=True,
                    past_key_values=pkv, attn_mode=cfg.attn_mode,
                )
                return o.last_hidden_state[:, -1, :], cur_attention, past_length + 1, o.past_key_values

            for _g in range(max_groups):
                for _p in range(G):
                    prev, cur_attention, past_length, pkv = ar_step(prev.unsqueeze(1).to(prev.dtype), cur_attention, past_length, pkv)
                end_logits.append(m.lm_head(prev.unsqueeze(1)).squeeze(1))
                prev, cur_attention, past_length, pkv = ar_step(end_embed, cur_attention, past_length, pkv)

            group_end_logits = torch.stack(end_logits, dim=1)
            if not torch.isfinite(group_end_logits).all():
                mn = torch.finfo(group_end_logits.dtype).min
                group_end_logits = torch.nan_to_num(group_end_logits, nan=mn, posinf=mn, neginf=mn)
            group_end_log_probs = torch.log_softmax(group_end_logits, dim=-1)[:, :, self.latent_end_id]
            if cfg.latent_group_mode == "max":
                chosen_idx = group_end_log_probs.argmax(dim=1)
            else:
                exceeds = group_end_log_probs >= math.log(0.99)
                has_any = exceeds.any(dim=1)
                first_exceed = torch.argmax(exceeds.to(group_end_log_probs.dtype), dim=1)
                chosen_idx = torch.where(has_any, first_exceed, group_end_log_probs.argmax(dim=1))
            candidate = torch.tensor([G * (g + 1) for g in range(max_groups)], device=device, dtype=torch.long)
            chosen_length = candidate[chosen_idx]

            prefix_len = (chosen_idx + 1) * (G + 1)
            body_mask = (torch.arange(body_len, device=device).unsqueeze(0) < prefix_len.unsqueeze(1)).to(attention_mask.dtype)
            action_zero = torch.zeros(B, action_token_num, D, dtype=prev.dtype, device=device)
            tail_mask = torch.cat([body_mask, torch.ones(B, action_token_num, dtype=attention_mask.dtype, device=device)], dim=1)
            full_attention = torch.cat([prefill_mask, tail_mask], dim=1)
            cache_position_final = torch.arange(
                prefill_len + L + max_groups, prefill_len + L + max_groups + action_token_num, device=device, dtype=torch.long
            )
            out = m.model(
                inputs_embeds=action_zero, pixel_values=None, image_grid_thw=None, attention_mask=full_attention,
                cache_position=cache_position_final, past_key_values=pkv, return_dict=True, use_cache=False,
                action_length=action_token_num, attn_mode=cfg.attn_mode,
            )
            hidden = out.last_hidden_state
            logits = m.lm_head(hidden[:, -action_token_num:, :])[..., self.action_0_id:self.action_0_id + 256]
            if not torch.isfinite(logits).all():
                mn = torch.finfo(logits.dtype).min
                logits = torch.nan_to_num(logits, nan=mn, posinf=mn, neginf=mn)
            response = logits.argmax(dim=-1) + self.action_0_id

        norm = self.action_tokenizer.decode_token_ids_to_actions(response.cpu().numpy()).reshape(
            -1, cfg.action_chunks_len, cfg.action_token_len
        )
        norm[..., 6] = (norm[..., 6] >= 0.5).astype(int)
        actions = np.where(self.action_mask, 0.5 * (norm + 1) * (self.action_max - self.action_min) + self.action_min, norm)
        return actions, chosen_length.cpu().numpy()

    def act(self, images: list[np.ndarray], instructions: list[str]) -> dict:
        """images: agentview frames already rotated 180 degrees (get_libero_image). Returns (B, 8, 7) model actions."""
        t0 = time.perf_counter()
        batch = self._batch_inputs(images, instructions)
        actions, chosen = self._forward(batch)
        torch.cuda.synchronize(self.device)
        return {"actions": actions, "latent_length": chosen, "seconds": time.perf_counter() - t0,
                "prompt_lengths": batch["prompt_lengths"]}
