"""Side-by-side demo video: LaST-R1 alone vs LaST-R1 + RoboPilot re-grasp, same held-out start state.

  python -m robopilot.analysis.demo_video results/last_r1/formal_r5 t0_s24 t7_s18 t8_s35 --out demo.mp4

Top row: the `monitor` arm (detector runs, never intervenes). Bottom row: the `qwen8b_dvpick` arm.
Both rows play the recorded rollouts in simulation time (20 Hz control = real time). The simulation is
paused while Qwen runs; the video shows that pause shortened and states the measured latency.
Rollout frames are stored as the VLA sees them (rotated 180 deg from the raw render, i.e. mirrored);
they are flipped left-right here so they match the upright still Qwen looked at.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 20
FONT = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
BG, FG, DIM = (18, 20, 24), (235, 235, 235), (150, 155, 165)
C = {"vla": (70, 130, 220), "alarm": (220, 60, 60), "home": (230, 150, 40), "qwen": (160, 90, 220),
     "pick": (230, 150, 40), "ok": (60, 180, 90), "fail": (220, 60, 60), "box": (60, 220, 110)}
ALARMS = {"repeat_empty": "2 empty grasps in a row", "close_loop": "6 closes, nothing grasped",
          "slip": "object slipped"}
CROP_W, CROP_H = 924, 560          # the still Qwen sees (robopilot.perception.ground_eval.CROP)
IMG = 290                          # rollout tile size
STILL_W = 620
STILL_H = round(STILL_W * CROP_H / CROP_W)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def frames(path: Path):
    import imageio.v3 as iio

    v = iio.imread(path)                      # (T, 256, 512, 3): agentview | wrist
    return v[:, :, :256][:, :, ::-1], v[:, :, 256:][:, :, ::-1]


def pill(d, xy, text, color, size=15):
    f = font(size, True)
    x, y = xy
    w = d.textlength(text, font=f)
    d.rounded_rectangle([x, y, x + w + 16, y + size + 10], radius=6, fill=color)
    d.text((x + 8, y + 4), text, font=f, fill=(255, 255, 255))


def parse_boxes(text):
    from robopilot.perception.ground_eval import parse_boxes as pb

    return pb(text or "")


class Episode:
    def __init__(self, root: Path, key: str, meta: dict):
        self.key = key
        self.mon = json.loads((root / "monitor" / key / "episode.json").read_text())
        self.dv = json.loads((root / "qwen8b_dvpick" / key / "episode.json").read_text())
        self.mon_av, self.mon_wr = frames(root / "monitor" / key / "rollout.mp4")
        self.dv_av, self.dv_wr = frames(root / "qwen8b_dvpick" / key / "rollout.mp4")
        task, trial = self.dv["task_id"], self.dv["trial_id"]
        self.shift = float(np.hypot(*meta["tasks"][str(task)]["offsets_cm"][trial]))
        self.qwen = [e for e in self.dv["events"] if e.get("chooser") == "reaim_qwen"]
        self.recov = [e for e in self.dv["events"] if e.get("type") == "recovery"]
        self.dv_alarms = [e for e in self.dv["events"] if e.get("type") in ALARMS]
        self.mon_alarms = [e for e in self.mon["events"] if e.get("type") in ALARMS]
        base = Path(root).resolve().parents[2]
        for q in self.qwen:
            p = base / q["image"]
            q["_still"] = Image.open(p).convert("RGB")
            n = q.get("n_cands") or 0
            q["_close"] = [Image.open(p.with_name(f"{p.stem}_{k:02d}.png")).convert("RGB") for k in range(2, n + 2)]
            q["_cands"] = parse_boxes(q.get("detect_text"))
            v = q.get("verify_text") or ""
            q["_pick"] = int(json.loads(v)["index"]) - 1 if '"index"' in v else None

    def dv_phase(self, t):
        """Phase label of the RoboPilot row after `t` simulated steps."""
        if self.dv["success"] and t >= self.dv["finish_step"]:
            return "SUCCESS", C["ok"]
        for r in self.recov:
            if r["t"] <= t < r.get("t_end", r["t"]):
                return ("RETURN HOME", C["home"]) if r["name"] == "return_home" else ("SCRIPTED PICK", C["pick"])
        if any(a["t"] <= t < a["t"] + 1 for a in self.dv_alarms):
            return "ALARM", C["alarm"]
        if self.recov and t >= self.recov[-1].get("t_end", 0):
            return "VLA (control handed back)", C["vla"]
        return "VLA", C["vla"]

    def mon_phase(self, t):
        if t >= self.mon["finish_step"]:
            return ("SUCCESS", C["ok"]) if self.mon["success"] else ("FAILED: time limit", C["fail"])
        return "VLA", C["vla"]


def draw_row(canvas, d, y, label, av, wr, phase, note):
    d.text((14, y), label, font=font(17, True), fill=FG)
    canvas.paste(Image.fromarray(av).resize((IMG, IMG), Image.LANCZOS), (14, y + 26))
    canvas.paste(Image.fromarray(wr).resize((IMG, IMG), Image.LANCZOS), (14 + IMG + 8, y + 26))
    d.text((18, y + 26 + IMG - 20), "fixed camera", font=font(12), fill=(255, 255, 255))
    d.text((14 + IMG + 12, y + 26 + IMG - 20), "wrist camera", font=font(12), fill=(255, 255, 255))
    pill(d, (20, y + 32), *phase)
    if note:
        pill(d, (14 + IMG + 14, y + 32), note, C["alarm"] if note.startswith("ALARM") else (120, 60, 60), 13)


def draw_still(canvas, d, q, stage):
    """stage: 0 = nothing yet, 1 = all detections, 2 = verified pick + close-ups."""
    x0, y0 = 646, 86
    d.text((x0, 60), "What Qwen3-VL-8B sees (fixed camera, after returning home)", font=font(15, True), fill=FG)
    if q is None:
        d.rectangle([x0, y0, x0 + STILL_W, y0 + STILL_H], outline=(60, 64, 72), width=2)
        d.text((x0 + 40, y0 + STILL_H // 2 - 22), "Qwen is only called after the detector raises an alarm.",
               font=font(15), fill=DIM)
        d.text((x0 + 40, y0 + STILL_H // 2 + 4), "Normal steps run on the VLA alone (0.64 s per 8-step chunk).",
               font=font(15), fill=DIM)
        return
    s = STILL_W / CROP_W
    canvas.paste(q["_still"].resize((STILL_W, STILL_H), Image.LANCZOS), (x0, y0))
    for i, b in enumerate(q["_cands"]):
        bx = [b[0] * CROP_W / 1000 * s + x0, b[1] * CROP_H / 1000 * s + y0,
              b[2] * CROP_W / 1000 * s + x0, b[3] * CROP_H / 1000 * s + y0]
        chosen = stage == 2 and i == q["_pick"]
        col = C["box"] if chosen else (230, 230, 230)
        d.rectangle(bx, outline=col, width=4 if chosen else 2)
        d.rectangle([bx[0], bx[1] - 18, bx[0] + 18, bx[1]], fill=col)
        d.text((bx[0] + 4, bx[1] - 17), str(i + 1), font=font(13, True), fill=(0, 0, 0))
    yc = y0 + STILL_H + 10
    obj = q["_obj"]
    if stage == 1:
        d.text((x0, yc), f"Step 1  detect: \"list every object on the floor\" -> {len(q['_cands'])} boxes",
               font=font(15, True), fill=FG)
    if stage == 2:
        d.text((x0, yc), f"Step 2  verify: \"which close-up is the {obj}?\" -> #{q['_pick'] + 1}",
               font=font(15, True), fill=FG)
        n = len(q["_close"])
        side = min(96, (STILL_W - 6 * (n - 1)) // max(n, 1))
        for i, im in enumerate(q["_close"]):
            xx = x0 + i * (side + 6)
            canvas.paste(im.resize((side, side), Image.LANCZOS), (xx, yc + 26))
            if i == q["_pick"]:
                d.rectangle([xx - 3, yc + 23, xx + side + 2, yc + 26 + side + 2], outline=C["box"], width=4)
            d.text((xx + 4, yc + 28), str(i + 1), font=font(13, True), fill=(255, 255, 255))
        d.text((x0, yc + 34 + side),
               f"Box -> calibrated camera -> grasp point {q['est_err_cm']:.1f} cm from the true centre",
               font=font(14), fill=FG)
        d.text((x0, yc + 56 + side), f"Qwen time {q['qwen_seconds']:.1f} s on a V100 (simulation paused; shortened here)",
               font=font(13), fill=DIM)


def compose(ep: Episode, t, q, stage, note_dv=None, note_mon=None, freeze=False):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((14, 10), f"\"{ep.dv['instruction']}\"", font=font(19, True), fill=FG)
    d.text((14, 36), f"Held-out start state: target moved {ep.shift:.1f} cm from where it sat during training",
           font=font(14), fill=DIM)
    d.text((W - 230, 12), f"sim step {min(t, 320):3d} / 320", font=font(17, True), fill=FG)
    tm = min(t, len(ep.mon_av) - 1)
    td = min(t, len(ep.dv_av) - 1)
    draw_row(canvas, d, 66, "LaST-R1 alone", ep.mon_av[tm], ep.mon_wr[tm], ep.mon_phase(t), note_mon)
    draw_row(canvas, d, 394, "LaST-R1 + RoboPilot", ep.dv_av[td], ep.dv_wr[td],
             ("QWEN LOCATING TARGET", C["qwen"]) if freeze else ep.dv_phase(t), note_dv)
    draw_still(canvas, d, q, stage)
    return np.asarray(canvas)


def episode_frames(ep: Episode):
    q_by_t = {q["t"]: q for q in ep.qwen}
    for q in ep.qwen:
        q["_obj"] = ep.dv["instruction"].split("pick up the ")[-1].split(" and")[0]
    end = max(ep.mon["finish_step"], ep.dv["finish_step"])
    shown, note_dv, note_mon, keep = None, {}, {}, 30
    for a in ep.dv_alarms:
        note_dv.update({a["t"] + k: "ALARM: " + ALARMS[a["type"]] for k in range(keep)})
    for a in ep.mon_alarms:
        note_mon.update({a["t"] + k: "alarm logged, no action taken" for k in range(keep)})
    for t in range(end + 1):
        # frame index t shows the state after t steps; pause before the pick that follows Qwen
        if t in q_by_t:
            shown = q_by_t[t]
            for _ in range(int(1.5 * FPS)):
                yield compose(ep, t, shown, 1, None, None, True)
            for _ in range(int(3.5 * FPS)):
                yield compose(ep, t, shown, 2, None, None, True)
        f = compose(ep, t, shown, 2 if shown else 0, note_dv.get(t), note_mon.get(t))
        yield f
        if t in {a["t"] for a in ep.dv_alarms} and not any(r["t"] < t for r in ep.recov):
            for _ in range(int(0.8 * FPS)):         # hold on the first alarm so it can be read
                yield f
    for _ in range(int(1.5 * FPS)):
        yield f


def card(lines, sizes=None):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    y = 120
    for i, (text, size, bold, col) in enumerate(lines):
        d.text((90, y), text, font=font(size, bold), fill=col)
        y += int(size * 1.6)
    return np.asarray(canvas)


def results_card():
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((90, 60), "Held-out test: 150 shifted start states, all arms strictly paired",
           font=font(26, True), fill=FG)
    d.text((90, 100), "LIBERO-Object soup / milk / pudding x 50 states, target shifted up to 5 cm per axis. "
                      "Identical actions up to the first alarm.", font=font(15), fill=DIM)
    rows = [("LaST-R1 alone (detector only)", "65", "-", (150, 155, 165)),
            ("+ return home on alarm", "75", "10 / 0", (150, 155, 165)),
            ("+ Qwen3-VL-8B picks a recovery primitive", "75", "10 / 0", (150, 155, 165)),
            ("+ Qwen single box -> re-grasp", "88", "23 / 0", (200, 200, 200)),
            ("+ Qwen detect -> verify -> re-grasp (RoboPilot)", "95", "30 / 0", C["box"]),
            ("  true object position -> re-grasp (upper bound)", "110", "45 / 0", (150, 155, 165))]
    y = 160
    d.text((90, y), "configuration", font=font(16, True), fill=DIM)
    d.text((760, y), "success / 150", font=font(16, True), fill=DIM)
    d.text((960, y), "rescued / broken", font=font(16, True), fill=DIM)
    y += 40
    for name, s, rb, col in rows:
        d.text((90, y), name, font=font(22, col == C["box"]), fill=col)
        d.text((800, y), s, font=font(22, True), fill=col)
        d.text((990, y), rb, font=font(22), fill=col)
        y += 52
    d.text((90, y + 20), "Rescued = failed alone, succeeded with recovery. Broken = the reverse. "
                         "On its original training states LaST-R1 succeeds 147 / 150.", font=font(15), fill=DIM)
    d.text((90, y + 46), "Here an LLM choosing the primitive added nothing over a fixed rule; "
                         "telling the robot where the object is did.", font=font(15, True), fill=FG)
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--init-meta", type=Path, default=Path("configs/region_inits/r5/meta.json"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import imageio.v2 as imageio

    meta = json.loads(a.init_meta.read_text())
    w = imageio.get_writer(a.out, fps=FPS, codec="libx264", quality=None, ffmpeg_params=["-crf", "23"],
                           pixelformat="yuv420p", macro_block_size=8)
    title = card([
        ("RoboPilot", 44, True, FG),
        ("Failure detection and vision-guided re-grasp for a VLA policy", 26, False, FG),
        ("", 12, False, FG),
        ("LaST-R1 (Qwen3-VL-4B VLA) runs the arm in LIBERO-Object (MuJoCo).", 18, False, DIM),
        ("On its training start states it succeeds 147/150. Move the target a few cm and it drops to 65/150:", 18, False, DIM),
        ("it keeps closing the gripper near where the object used to be.", 18, False, DIM),
        ("", 12, False, FG),
        ("RoboPilot watches the gripper signals, raises an alarm on repeated empty grasps, asks", 18, False, DIM),
        ("Qwen3-VL-8B where the object really is, re-grasps with a scripted pick, then hands control back.", 18, False, DIM),
        ("", 12, False, FG),
        ("Each clip below: the same start state, played twice in simulation time.", 18, True, FG),
    ])
    n = 0
    for _ in range(int(6 * FPS)):
        w.append_data(title); n += 1
    for key in a.episodes:
        ep = Episode(a.root, key, meta)
        for f in episode_frames(ep):
            w.append_data(f); n += 1
    res = results_card()
    for _ in range(int(8 * FPS)):
        w.append_data(res); n += 1
    w.close()
    print(f"{a.out}: {n} frames, {n / FPS:.1f} s")


if __name__ == "__main__":
    main()
