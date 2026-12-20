"""Qwen VLM worker process: reads JSON requests on stdin, writes one JSON answer per line on stdout.

Runs with the system scicomp-llm-env Python (transformers 5.x supports qwen3_5); the LaST-R1 process
uses the authors' transformers 4.57 fork, so the two models live in separate processes on one GPU.

request:  {"id": ..., "prompt": str, "images": [png paths], "max_new_tokens": int}
answer:   {"id": ..., "text": str, "seconds": float}
"""
import json
import os
import sys
import time


def main():
    model_dir = sys.argv[1]
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # library prints go to stderr
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16,
        device_map="auto" if torch.cuda.device_count() > 1 else {"": 0},
        attn_implementation="sdpa", local_files_only=True
    ).eval()
    print(json.dumps({"ready": True, "mem_gb": round(torch.cuda.memory_allocated() / 1e9, 1)}), file=out, flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in req.get("images", [])]
        content.append({"type": "text", "text": req["prompt"]})
        inputs = proc.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to(model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(**inputs, do_sample=False, max_new_tokens=req.get("max_new_tokens", 160))
        text = proc.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(json.dumps({"id": req.get("id"), "text": text, "seconds": round(time.perf_counter() - t0, 3)}),
              file=out, flush=True)


if __name__ == "__main__":
    main()
