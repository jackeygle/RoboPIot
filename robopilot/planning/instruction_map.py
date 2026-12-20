"""Map a free-form (Chinese or English) request to one LIBERO-Object standard instruction with Qwen.

  python -m robopilot.planning.instruction_map --model <qwen dir> --items configs/instruction_paraphrases.json --out <jsonl>

Greedy decoding, thinking disabled, answer must be one integer 0-9 or the word NONE.
Reports accuracy, rejection behaviour on unmappable requests, and latency.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

STANDARD = [
    "pick up the alphabet soup and place it in the basket",
    "pick up the cream cheese and place it in the basket",
    "pick up the salad dressing and place it in the basket",
    "pick up the bbq sauce and place it in the basket",
    "pick up the ketchup and place it in the basket",
    "pick up the tomato sauce and place it in the basket",
    "pick up the butter and place it in the basket",
    "pick up the milk and place it in the basket",
    "pick up the chocolate pudding and place it in the basket",
    "pick up the orange juice and place it in the basket",
]

PROMPT = """You control a robot arm that can execute exactly one of these tasks:
{options}

A user wrote: "{text}"

If the request asks for exactly one of the tasks above, answer with its number only.
If it asks for anything else (another object, another action, several objects, or no task), answer NONE.
Answer:"""


def build_prompt(text: str) -> str:
    options = "\n".join(f"{i}. {s}" for i, s in enumerate(STANDARD))
    return PROMPT.format(options=options, text=text)


def parse(answer: str):
    a = answer.strip().upper()
    if re.fullmatch(r"NONE\.?", a):
        return None, True
    m = re.fullmatch(r"(\d)\.?", a)
    if m:
        return int(m.group(1)), True
    return None, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", default="configs/instruction_paraphrases.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = json.loads(Path(args.items).read_text())["items"]

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    tok = processor.tokenizer
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    mapping = "balanced" if torch.cuda.device_count() > 1 else {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=dtype, device_map=mapping, attn_implementation="sdpa", local_files_only=True
    ).eval()
    rows = []
    for it in items:
        text = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": build_prompt(it["text"])}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inp = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inp, do_sample=False, max_new_tokens=6, pad_token_id=tok.pad_token_id)
        dt = time.perf_counter() - t0
        ans = tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
        pred, ok = parse(ans)
        rows.append({**it, "raw": ans, "pred": pred, "parsed": ok, "correct": ok and pred == it["target"],
                     "seconds": round(dt, 3)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    mappable = [r for r in rows if r["target"] is not None]
    unmappable = [r for r in rows if r["target"] is None]
    summary = {
        "model": args.model, "device": torch.cuda.get_device_name(0), "n_gpus": torch.cuda.device_count(),
        "mappable_correct": sum(r["correct"] for r in mappable), "mappable_n": len(mappable),
        "unmappable_rejected": sum(r["correct"] for r in unmappable), "unmappable_n": len(unmappable),
        "unparsed": sum(not r["parsed"] for r in rows),
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2],
    }
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
