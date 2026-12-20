"""Side-by-side video of LaST-R1 and PEAR on the same LIBERO initial state, on the simulator clock.

  python -m robopilot.analysis.paired_video <lastr1 episode dir> <pear episode dir> --out x.mp4

Both rows play at the 20 Hz simulator clock sampled at 10 fps, so inference waiting is not shown as
video time; each row labels the source of the cumulative latency.
LaST-R1: logged batch calls or a labelled estimate for legacy logs.
PEAR: the logged per-turn latency of the turn that produced the current step (concurrent run, see report).
PEAR frames come from scripts/replay.py (verified rewards); LaST-R1 frames from robopilot.eval_vla.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
W, H, BAR = 1024, 512, 56


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def check_pair(ep, summary):
    for key in ("suite", "task_id", "trial_id", "instruction"):
        if ep[key] != summary[key]:
            raise ValueError(f"Different {key} in paired video")
    if any(ep.get(k) or summary.get(k) for k in ("init_dir", "perturb")):
        raise ValueError("This video requires the standard unperturbed initial state")
    if ep.get("strategy", "none") not in ("none", "monitor"):
        raise ValueError("Recovery runs need their own latency accounting")


def latency(ep, call_s):
    n = ep["finish_step"]
    if "call_times" not in ep:
        return [((s + 7) // 8) * call_s for s in range(n + 1)], "batch-1 estimate"
    calls = ep["call_times"]
    if not calls or len(calls) != ep["policy_calls"] or calls[0]["start"] != 0:
        raise ValueError("Missing policy timings")
    wait = [0.0] * (n + 1)
    for c in calls:
        wait[c["start"] + 1] += c["seconds"]
    return np.cumsum(wait), "logged batch calls"


def lastr1_track(ep_dir: Path, call_s: float):
    ep = json.loads((ep_dir / "episode.json").read_text())
    frames = [
        f for f in imageio.get_reader(ep_dir / "rollout.mp4")
    ]  # frame i = after sim step i
    n = len(frames) - 1
    if n != ep["finish_step"]:
        raise ValueError("Truncated LaST-R1 video")
    wait, label = latency(ep, call_s)
    return {
        "label": label,
        "name": "LaST-R1  (VLA, 4B)",
        "frames": frames,
        "wait": wait,
        "steps": n,
        "success": ep["success"],
        "task": f"LIBERO-Object task {ep['task_id']}, init state {ep['trial_id']}",
        "instruction": ep["instruction"],
    }


def pear_track(ep_dir: Path):
    rows = [
        json.loads(l) for l in (ep_dir / "trajectory.jsonl").read_text().splitlines()
    ]
    summary = json.loads((ep_dir / "summary.json").read_text())
    reader = [
        f for f in imageio.get_reader(ep_dir / "rollout.mp4")
    ]  # replay.py: start, even steps, last, 10 hold
    n = summary["native_steps"]
    sampled = [0] + [s for s in range(1, n + 1) if s % 2 == 0 or s == n]
    by_step = {
        s: reader[i][40:] for i, s in enumerate(sampled)
    }  # drop replay.py header bar
    frames = []
    last = by_step[0]
    for s in range(n + 1):
        last = by_step.get(s, last)
        frames.append(np.asarray(Image.fromarray(last).resize((W, H))))
    ends = [r["observation"]["native_steps"] for r in rows]
    lat = [r["latency_s"] if i else 0.0 for i, r in enumerate(rows)]
    wait = []
    for s in range(n + 1):
        turns_needed = (
            next((i for i, e in enumerate(ends) if e >= s), len(ends) - 1)
            if s > 0
            else 0
        )
        wait.append(sum(lat[1 : turns_needed + 1]))
    return {
        "label": "logged turns",
        "name": "PEAR  (reasoning VLM)",
        "frames": frames,
        "wait": wait,
        "steps": n,
        "success": bool(summary.get("success")),
    }


def panel(track, step, total_frames_done):
    s = min(step, track["steps"])
    img = Image.new("RGB", (W, H + BAR), "#101929")
    img.paste(
        Image.fromarray(np.asarray(Image.fromarray(track["frames"][s]).resize((W, H)))),
        (0, BAR),
    )
    d = ImageDraw.Draw(img)
    d.text((14, 14), track["name"], fill="#ffcf75", font=font(22, True))
    d.text((430, 8), f"sim step {s:3d}", fill="white", font=font(18))
    d.text(
        (430, 30),
        f"{track['label']} {track['wait'][s]:7.1f} s",
        fill="#b2c2d3",
        font=font(18),
    )
    if step >= track["steps"]:
        ok = track["success"]
        d.rounded_rectangle([830, 10, 1010, 46], 8, fill="#1f7a4d" if ok else "#8a2c2c")
        d.text(
            (846, 15), "SUCCESS" if ok else "FAILED", fill="white", font=font(20, True)
        )
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lastr1", type=Path)
    ap.add_argument("pear", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lastr1-call-s", type=float, default=0.60)
    a = ap.parse_args()
    check_pair(
        json.loads((a.lastr1 / "episode.json").read_text()),
        json.loads((a.pear / "summary.json").read_text()),
    )
    L, P = lastr1_track(a.lastr1, a.lastr1_call_s), pear_track(a.pear)
    end = max(L["steps"], P["steps"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        a.out, fps=10, codec="libx264", quality=7, macro_block_size=8
    ) as v:
        title = Image.new("RGB", (W, 72), "#0b1320")
        d = ImageDraw.Draw(title)
        d.text((14, 8), f'"{L["instruction"]}"', fill="white", font=font(20, True))
        d.text(
            (14, 40),
            f"{L['task']} | same start, simulator clock | different inference batching",
            fill="#b2c2d3",
            font=font(14),
        )
        title = np.asarray(title)
        steps = list(range(0, end + 1, 2)) + [end] * 20
        for s in steps:
            v.append_data(
                np.concatenate([title, panel(L, s, s), panel(P, s, s)], axis=0)
            )
    print(a.out)


if __name__ == "__main__":
    main()
