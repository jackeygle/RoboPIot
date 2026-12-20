"""Figures for the README: pipeline diagram, failure-mode scene, re-aim example.

  python -m robopilot.analysis.readme_figures --out docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path("results/last_r1/formal_r5")
INK, MUTED, BLUE, RED, ORANGE, PURPLE, GREEN = "#222", "#777", "#3a78d0", "#d0453c", "#e08a1e", "#8a55c8", "#2e9e5b"
TASKS = {0: "alphabet soup", 7: "milk", 8: "chocolate pudding"}


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=color, lw=2))
    ax.text(x + 0.12, y + h - 0.16, title, ha="left", va="top", fontsize=10.5, weight="bold", color=color)
    ax.text(x + 0.12, y + h - 0.48, body, ha="left", va="top", fontsize=8.6, color=INK, linespacing=1.35)


def arrow(ax, a, b, color=INK, text=None, off=(0, 0.12), rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=8.5,
                color=color)


def pipeline(out: Path):
    fig, ax = plt.subplots(figsize=(12, 5.75))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.75)
    ax.axis("off")
    # normal loop
    box(ax, 0.2, 3.3, 2.6, 1.7, "Observation", "fixed camera 256 px\nwrist camera 256 px\ntask instruction", INK)
    box(ax, 3.6, 3.3, 2.9, 1.7, "LaST-R1 (VLA)", "Qwen3-VL-4B + latent CoT\n8-step action chunks\n0.64 s per chunk (V100 fp16)", BLUE)
    box(ax, 7.3, 3.3, 2.5, 1.7, "LIBERO-Object", "MuJoCo / robosuite\nPanda arm, 20 Hz\n320-step budget", INK)
    box(ax, 10.1, 3.3, 1.75, 1.7, "Detector", "gripper command\n+ finger width\nno images", RED)
    arrow(ax, (2.8, 4.15), (3.6, 4.15))
    arrow(ax, (6.5, 4.15), (7.3, 4.15), text="actions")
    arrow(ax, (9.8, 4.15), (10.1, 4.15))
    arrow(ax, (8.55, 5.0), (1.5, 5.0), color=MUTED, text="next frame", off=(0, 0.1), rad=0.12)
    # recovery chain, right to left: starts under the detector, ends under the observation
    steps = [("1  Return home", "fixed joint pose,\nclears the view", ORANGE),
             ("2  Snapshot", "fixed camera, 1024 px\nworkspace crop +\n2048 px still", INK),
             ("3  Qwen3-VL-8B", "detect all objects ->\nclose-up per box ->\n\"which is the milk?\"", PURPLE),
             ("4  Box -> 3D point", "calibrated camera,\nobject depth = width,\nfloor at z = 0", INK),
             ("5  Scripted pick", "hover, descend, close,\nlift 10 cm", ORANGE)]
    x = 9.7
    for i, (t, b, c) in enumerate(steps):
        box(ax, x, 0.35, 2.15, 1.75, t, b, c)
        if i:
            arrow(ax, (x + 2.37, 1.22), (x + 2.15, 1.22))
        x -= 2.37
    arrow(ax, (10.97, 3.3), (10.97, 2.1), color=RED)
    ax.text(10.85, 2.7, "alarm: 2 empty grasps, 6 closes\nwithout a grasp, or a slip", ha="right", va="center",
            fontsize=8.6, color=RED)
    arrow(ax, (1.3, 2.1), (1.3, 3.3), color=GREEN)
    ax.text(1.45, 2.7, "hand control back to the VLA\n(old action chunk discarded)", ha="left", va="center",
            fontsize=8.6, color=GREEN)
    ax.text(6.0, 0.1, "at most 2 recoveries per episode, inside the same 320-step budget", ha="center",
            fontsize=8.6, color=MUTED)
    fig.savefig(out / "pipeline.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def first_closes(arm="monitor"):
    meta = json.loads(Path("configs/region_inits/r5/meta.json").read_text())
    rows = []
    for task in TASKS:
        tgt, offs = meta["tasks"][str(task)]["target"], meta["tasks"][str(task)]["offsets_cm"]
        for s in range(50):
            d = ROOT / arm / f"t{task}_s{s:02d}"
            ep = json.loads((d / "episode.json").read_text())
            steps = [json.loads(line) for line in open(d / "steps.jsonl")]
            obj = np.array(steps[0]["objects"][tgt][:2]) * 100
            old = obj - np.array(offs[s])
            close = next((x for x in steps[1:] if x["action"][-1] > 0), None)
            if close is None:
                continue
            p = np.array(close["eef_pos"][:2]) * 100
            rows.append(dict(task=task, ok=ep["success"], obj=obj, old=old, close=p))
    return rows


def failure_scene(out: Path):
    """Top-down sketch in the object's frame: shift direction along +x, true position at the origin."""
    rows = first_closes()
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    for ax, task in zip(axs, TASKS):
        r = [x for x in rows if x["task"] == task and not x["ok"]]
        nearer_old = 0
        for x in r:
            v = x["obj"] - x["old"]
            d = np.linalg.norm(v)
            u = v / d
            R = np.array([[u[0], u[1]], [-u[1], u[0]]])
            c = R @ (x["close"] - x["obj"])
            o = R @ (x["old"] - x["obj"])
            nearer = np.linalg.norm(x["close"] - x["old"]) < np.linalg.norm(x["close"] - x["obj"])
            nearer_old += nearer
            ax.plot([o[0], c[0]], [o[1], c[1]], color="#ddd", lw=0.8, zorder=1)
            ax.scatter(o[0], o[1], marker="x", s=26, color=MUTED, zorder=2)
            ax.scatter(c[0], c[1], s=22, color=RED if nearer else ORANGE, zorder=3, ec="white", lw=0.5)
        ax.scatter(0, 0, s=260, marker="o", fc="none", ec=GREEN, lw=2.4, zorder=4)
        ax.scatter(0, 0, s=18, color=GREEN, zorder=4)
        ax.annotate("", xy=(0, -4.2), xytext=(-4.6, -4.2), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
        ax.text(-2.3, -4.75, "shift direction", ha="center", fontsize=8.5, color=INK)
        ax.set_title(f"{TASKS[task]}: {len(r)} failures\nfirst close nearer the old spot: {nearer_old}/{len(r)}",
                     fontsize=10.5)
        ax.set_xlim(-7.6, 4)
        ax.set_ylim(-5.3, 5.3)
        ax.set_aspect("equal")
        ax.set_xlabel("cm along the shift (object now at 0)")
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("cm across the shift")
    from matplotlib.lines import Line2D

    h = [Line2D([], [], marker="o", ls="", mfc="none", mec=GREEN, mew=2, ms=11, label="where the object is now"),
         Line2D([], [], marker="x", ls="", color=MUTED, label="where it sat in training"),
         Line2D([], [], marker="o", ls="", color=RED, label="first gripper close, nearer the old spot"),
         Line2D([], [], marker="o", ls="", color=ORANGE, label="first gripper close, nearer the new spot")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("LaST-R1 alone on held-out start states: where the gripper first closes (failed episodes)",
                 fontsize=12, weight="bold", y=1.02)
    fig.savefig(out / "failure_mode.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def reaim_example(out: Path, key="t7_s18", at=110):
    """One frame of the demo video at the verify stage."""
    from PIL import Image

    from robopilot.analysis import demo_video as dv

    meta = json.loads(Path("configs/region_inits/r5/meta.json").read_text())
    ep = dv.Episode(ROOT, key, meta)
    q = next(q for q in ep.qwen if q["t"] == at)
    q["_obj"] = ep.dv["instruction"].split("pick up the ")[-1].split(" and")[0]
    Image.fromarray(dv.compose(ep, at, q, 2, freeze=True)).save(out / "reaim_example.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pipeline(a.out)
    failure_scene(a.out)
    reaim_example(a.out)


if __name__ == "__main__":
    main()
