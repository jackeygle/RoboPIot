"""Offline test: can a VLM find the target object in the fixed camera well enough to re-aim the arm?

Stage 1 (render, CPU):  python -m robopilot.perception.ground_eval render --tasks 1,2,3 \
                            --init-dir configs/region_inits/r5_dev --out results/ground/dev
Stage 2 (ground, GPU):  system python -m robopilot.perception.ground_eval ground --model <Qwen3-VL dir> --out ...
Stage 3 (score, CPU):   python -m robopilot.perception.ground_eval score --out ...

Images are rendered with the arm at its start pose (after the 10 wait steps), which is where the
re-aim recovery takes its picture after return_home. Object poses are saved for scoring only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

SIZES = (256, 512)
CAM = "agentview"
# Fixed crop of the 1024 px render that covers the floor workspace (objects and basket), so small
# objects get more pixels. Chosen from the camera layout, not from object positions.
CROP = {"key": "c1024", "size": 1024, "x0": 100, "y0": 290, "w": 924, "h": 560}


def render(a):
    from robopilot.envs.libero_worker import _setup_render

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] if a.render == "egl" else None
    _setup_render(a.render, "0" if gpu is not None else None)  # EGL ids index visible devices
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from PIL import Image

    from robopilot.eval_vla import parse_range
    from robopilot.perception.camera import camera_params, crop_params, project

    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()[a.suite]()
    rows = []
    for k in parse_range(a.tasks):
        task = suite.get_task(k)
        inits = np.load(Path(a.init_dir) / f"{a.suite}_task{k}.npy") if a.init_dir else torch.load(
            os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file),
            weights_only=False,
        )
        env = OffScreenRenderEnv(
            bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
            camera_heights=256,
            camera_widths=256,
        )
        for i in parse_range(a.trials):
            env.seed(0)
            env.reset()
            env.set_init_state(inits[i])
            for _ in range(10):
                env.step([0, 0, 0, 0, 0, 0, -1])
            sim = env.env.sim
            target = [o for o in env.env.obj_of_interest if not o.startswith("basket")][0]
            objects = {
                name: sim.data.body_xpos[sim.model.body_name2id(obj.root_body)].tolist()
                for name, obj in env.env.objects_dict.items()
            }
            row = {"task_id": k, "trial_id": i, "instruction": task.language, "target": target,
                   "objects": objects, "cams": {}, "images": {}}
            for s in SIZES:
                img = sim.render(camera_name=CAM, height=s, width=s)[::-1]  # upright
                p = out / "img" / f"t{k}_s{i:02d}_{s}.png"
                Image.fromarray(img).save(p)
                cam = camera_params(sim, CAM, s)
                row["cams"][str(s)] = cam
                row["images"][str(s)] = str(p)
                row.setdefault("gt_uv", {})[str(s)] = project(cam, objects[target])[0].tolist()
            if a.hires:
                big = sim.render(camera_name=CAM, height=a.hires, width=a.hires)[::-1]
                p = out / "img" / f"t{k}_s{i:02d}_full{a.hires}.png"
                Image.fromarray(big).save(p)
                row["images"][f"full{a.hires}"] = str(p)
            if a.crop:
                c = CROP
                full = sim.render(camera_name=CAM, height=c["size"], width=c["size"])[::-1]
                img = full[c["y0"]:c["y0"] + c["h"], c["x0"]:c["x0"] + c["w"]]
                p = out / "img" / f"t{k}_s{i:02d}_{c['key']}.png"
                Image.fromarray(img).save(p)
                cam = crop_params(camera_params(sim, CAM, c["size"]), c["x0"], c["y0"], c["w"], c["h"])
                row["cams"][c["key"]] = cam
                row["images"][c["key"]] = str(p)
                row["gt_uv"][c["key"]] = project(cam, objects[target])[0].tolist()
            rows.append(row)
            print(k, i, target, np.round(row["gt_uv"]["512"], 1), flush=True)
        env.close()
    with open(out / "scenes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def object_phrase(target: str) -> str:
    return target.rsplit("_", 1)[0].replace("_", " ")


PROMPT = (
    'Locate the {obj} in this image (the robot task is "{instruction}"). '
    'Answer with JSON only: {{"bbox_2d": [x1, y1, x2, y2], "label": "{obj}"}}'
)


def ground(a):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out = Path(a.out)
    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True
    ).eval()
    rows = [json.loads(l) for l in open(out / "scenes.jsonl")]
    res = open(out / f"ground_{a.tag}.jsonl", "w")
    import time

    keys = a.keys.split(",")
    for r in rows:
        for s in keys:
            obj = object_phrase(r["target"])
            content = [
                {"type": "image", "image": Image.open(r["images"][str(s)]).convert("RGB")},
                {"type": "text", "text": PROMPT.format(obj=obj, instruction=r["instruction"])},
            ]
            inputs = proc.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", enable_thinking=False,  # as qwen_server.py
            ).to(model.device)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=80, do_sample=False)
            text = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            res.write(json.dumps({"task_id": r["task_id"], "trial_id": r["trial_id"], "size": s,
                                  "text": text, "seconds": round(time.time() - t0, 3)}) + "\n")
            res.flush()
            print(r["task_id"], r["trial_id"], s, text[:100], flush=True)


DETECT = ('List every object standing on the floor in this image (ignore the robot arm and the basket). '
          'Answer with JSON only: [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}, ...]')
VERIFY = ('The {k} images are close-ups of objects on the floor, numbered 1 to {k} in the order given. '
          'Which one is the {obj}? Answer with JSON only: {{"index": n}}')


def parse_boxes(text: str) -> list:
    return [[float(x) for x in m.group(1).split(",")]
            for m in re.finditer(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', text)
            if len(m.group(1).split(",")) == 4]


def closeups(full, boxes_norm, crop, scale, pad=0.3, out_px=336):
    """Cut each candidate (norm1000 box in the cropped view) out of a larger uncropped still."""
    from PIL import Image

    H, W = full.shape[:2]
    out = []
    for b in boxes_norm:
        x1, y1, x2, y2 = (np.array(b) * np.array([crop["w"], crop["h"], crop["w"], crop["h"]]) / 1000.0
                          + np.array([crop["x0"], crop["y0"], crop["x0"], crop["y0"]])) * scale
        w, h = x2 - x1, y2 - y1
        side = max(w, h) * (1 + 2 * pad)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        l, t = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
        r, btm = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
        out.append(Image.fromarray(full[t:btm, l:r]).resize((out_px, out_px), Image.LANCZOS))
    return out


def detect_verify(generate, view_img, full_img, obj, crop, scale, max_cands=10):
    """generate(images, prompt, max_new_tokens) -> (text, seconds). Returns (norm1000 box or None, log)."""
    det, s1 = generate([view_img], DETECT, 500)
    boxes = parse_boxes(det)[:max_cands]
    log = {"detect_text": det, "n_cands": len(boxes), "seconds": s1}
    if not boxes:
        return None, log
    crops = closeups(full_img, boxes, crop, scale)
    ver, s2 = generate(crops, VERIFY.format(k=len(crops), obj=obj), 20)
    log.update(verify_text=ver, seconds=s1 + s2)
    m = re.search(r'"index"\s*:\s*(\d+)', ver)
    if not m or not 1 <= int(m.group(1)) <= len(boxes):
        return None, log
    return boxes[int(m.group(1)) - 1], log


def ground_dv(a):
    """Detect-then-verify on the cropped view, close-ups from the full-resolution still."""
    import time

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    out = Path(a.out)
    proc = AutoProcessor.from_pretrained(a.model, local_files_only=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True
    ).eval()

    def generate(images, prompt, n):
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
        inputs = proc.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=False,
        ).to(model.device)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=n, do_sample=False)
        return proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0], time.time() - t0

    rows = [json.loads(l) for l in open(out / "scenes.jsonl")]
    full_key = f"full{a.full}"
    res = open(out / f"ground_{a.tag}.jsonl", "w")
    for r in rows:
        view = Image.open(r["images"]["c1024"]).convert("RGB")
        full = np.asarray(Image.open(r["images"][full_key]).convert("RGB"))
        box, log = detect_verify(generate, view, full, object_phrase(r["target"]), CROP, a.full / CROP["size"])
        text = json.dumps({"bbox_2d": box}) if box else "none"
        res.write(json.dumps({"task_id": r["task_id"], "trial_id": r["trial_id"], "size": "c1024", "text": text,
                              "seconds": round(log["seconds"], 3), **{k: v for k, v in log.items() if k != "seconds"}}) + "\n")
        res.flush()
        print(r["task_id"], r["trial_id"], log["n_cands"], text, flush=True)


def parse_bbox(text: str):
    m = re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', text)
    if not m:
        return None
    try:
        v = [float(x) for x in m.group(1).split(",")]
    except ValueError:
        return None
    return v if len(v) == 4 else None


def score(a):
    from robopilot.perception.camera import backproject_to_plane, locate_box_model, locate_from_bbox

    out = Path(a.out)
    scenes = {(r["task_id"], r["trial_id"]): r for r in map(json.loads, open(out / "scenes.jsonl"))}
    rows = []
    for gfile in sorted(out.glob("ground_*.jsonl")):
        tag = gfile.stem[len("ground_"):]
        for g in map(json.loads, open(gfile)):
            r = scenes[(g["task_id"], g["trial_id"])]
            s, cam = g["size"], r["cams"][str(g["size"])]
            W, H = cam.get("w", cam["size"]), cam.get("h", cam["size"])
            gt = np.array(r["objects"][r["target"]])
            box = parse_bbox(g["text"])
            for coords in ("pixel", "norm1000"):
                base = {"tag": tag, "size": s, "coords": coords, "task_id": r["task_id"],
                        "trial_id": r["trial_id"], "seconds": g["seconds"]}
                if box is None:
                    rows.append({**base, "method": "-", "err_cm": None})
                    continue
                b = np.array(box) * (np.array([W, H, W, H]) / 1000.0 if coords == "norm1000" else 1.0)
                uv_c = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
                inside = float(np.all((b[[0, 2]] >= -1) & (b[[0, 2]] <= W + 1) & (b[[1, 3]] >= -1) & (b[[1, 3]] <= H + 1)))
                for z in (0.02, 0.04, 0.06):
                    p = backproject_to_plane(cam, uv_c, z)[0]
                    rows.append({**base, "method": f"centre@{z}", "inside": inside,
                                 "err_cm": float(np.linalg.norm(p[:2] - gt[:2]) * 100)})
                lb = locate_box_model(cam, b)
                rows.append({**base, "method": "box_model", "inside": inside, "height_cm": lb["height"] * 100,
                             "err_cm": float(np.linalg.norm(np.array(lb["xy"]) - gt[:2]) * 100)})
                loc = locate_from_bbox(cam, b)
                rows.append({**base, "method": "bbox_geometry", "inside": inside, "height_cm": loc["height"] * 100,
                             "err_cm": float(np.linalg.norm(np.array(loc["xy"]) - gt[:2]) * 100)})
    with open(out / "score_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    groups = {}
    for r in rows:
        groups.setdefault((r["tag"], r["size"], r["coords"], r["method"]), []).append(r)
    summary = {}
    for key, rs in groups.items():
        if key[3] == "-":
            continue
        e = np.array([r["err_cm"] for r in rs])
        n_fail = len(groups.get(key[:3] + ("-",), []))
        bt = {}
        for r in rs:
            bt.setdefault(str(r["task_id"]), []).append(r["err_cm"])
        summary["|".join(map(str, key))] = {
            "n": len(e), "parse_fail": n_fail,
            "median_cm": round(float(np.median(e)), 2), "p90_cm": round(float(np.percentile(e, 90)), 2),
            "within_2cm": round(float(np.mean(e < 2)), 3),
            "by_task_median_cm": {k: round(float(np.median(v)), 2) for k, v in bt.items()},
            **({"height_cm_median_by_task": {k: round(float(np.median([r["height_cm"] for r in rs if str(r["task_id"]) == k])), 1) for k in bt}}
               if key[3] in ("bbox_geometry", "box_model") else {}),
        }
    (out / "score.json").write_text(json.dumps(summary, indent=1))
    for k, v in sorted(summary.items(), key=lambda kv: kv[1]["median_cm"]):
        print(k, v)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--suite", default="libero_object")
    r.add_argument("--tasks", default="1,2,3")
    r.add_argument("--trials", default="0-49")
    r.add_argument("--init-dir", default="")
    r.add_argument("--render", choices=["egl", "mesa"], default="egl")
    r.add_argument("--crop", action="store_true", help="also save the cropped 1024 px workspace view")
    r.add_argument("--hires", type=int, default=0, help="also save an uncropped still of this size, e.g. 2048")
    r.add_argument("--out", required=True)
    g = sub.add_parser("ground")
    g.add_argument("--model", required=True)
    g.add_argument("--tag", required=True)
    g.add_argument("--keys", default="256,512", help="image keys to query, e.g. c1024")
    g.add_argument("--out", required=True)
    d = sub.add_parser("ground_dv")
    d.add_argument("--model", required=True)
    d.add_argument("--tag", required=True)
    d.add_argument("--full", type=int, default=2048)
    d.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"render": render, "ground": ground, "ground_dv": ground_dv, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
