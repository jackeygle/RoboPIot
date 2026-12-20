"""Re-aim recovery: after return_home, find the target in a fixed-camera still and bring the gripper to it.

source  qwen    Qwen3-VL boxes the target in the still; the calibrated camera turns the box into a
                table position and an object height (robopilot.perception.camera.locate_box_model).
        oracle  diagnostic upper bound only: the simulator's target position, and the grasp height
                LaST-R1 itself used in its successful grasps of that object.
mode    hover   gripper above the target, then LaST-R1 takes over.
        pick    scripted grasp and 10 cm lift, then LaST-R1 takes over (carry and place).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from robopilot.perception.camera import locate_box_model

# Median end-effector height (m) when LaST-R1 closed on and held each object in successful episodes
# (results/last_r1/formal_r5/monitor and recdev_monitor). Used by the oracle arm only.
ORACLE_GRASP_Z = {
    "alphabet_soup": 0.047, "milk": 0.109, "chocolate_pudding": 0.024, "salad_dressing": 0.131,
    "cream_cheese": 0.013, "bbq_sauce": 0.073,
}
HOVER_ABOVE = 0.08  # hover this far above the grasp height
# Still taken for Qwen: 1024 px render cropped to the floor workspace (robopilot.perception.ground_eval.CROP;
# chosen on the dev tasks, where it took target localisation from ~20 cm to 1.5 cm median error).
SNAPSHOT = {"size": 1024, "crop": {"x0": 100, "y0": 290, "w": 924, "h": 560}}
PROMPT = (
    'Locate the {obj} in this image (the robot task is "{instruction}"). '
    'Answer with JSON only: {{"bbox_2d": [x1, y1, x2, y2], "label": "{obj}"}}'
)


def object_phrase(target: str) -> str:
    return target.rsplit("_", 1)[0].replace("_", " ")


def grasp_z_from_height(h: float) -> float:
    """Grasp 2.5 cm below the estimated top, never lower than 1.2 cm (fits LaST-R1's own grasps)."""
    return float(max(h - 0.025, 0.012))


def parse_bbox(text: str):
    import re

    m = re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', text)
    if not m:
        return None
    try:
        v = [float(x) for x in m.group(1).split(",")]
    except ValueError:
        return None
    return v if len(v) == 4 else None


class Reaim:
    def __init__(self, source: str, mode: str, qwen=None, log_dir: str | Path = ".", coords: str = "norm1000",
                 locator: str = "single"):
        assert source in ("qwen", "oracle") and mode in ("hover", "pick") and locator in ("single", "dv")
        self.source, self.mode, self.qwen, self.coords, self.locator = source, mode, qwen, coords, locator
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = 0

    def plan(self, snap: dict, episode: str) -> dict:
        """snap: the worker's snapshot reply. Returns a primitive command (or 'continue' if no estimate)."""
        self.n += 1
        target = snap["target"]
        obj = object_phrase(target)
        gt = snap.get("target_pos")
        log = {"chooser": f"reaim_{self.source}", "reason": "alarm", "source": self.source, "mode": self.mode,
               "gt_target_pos": gt}
        if self.source == "oracle":
            xy = gt[:2]
            z_grasp = ORACLE_GRASP_Z.get(obj.replace(" ", "_"), 0.04)
        else:
            p = self.dir / f"{episode}_{self.n:04d}.png"
            Image.fromarray(snap["image"]).save(p)
            if self.locator == "dv":
                # detect every object, then pick the target among close-ups (chosen on validation tasks 4,5,6,9)
                from robopilot.perception.ground_eval import CROP, detect_verify

                calls = {"k": 0}

                def generate(images, prompt, n):
                    paths = []
                    for im in images:
                        calls["k"] += 1
                        q = self.dir / f"{episode}_{self.n:04d}_{calls['k']:02d}.png"
                        (im if isinstance(im, Image.Image) else Image.fromarray(im)).save(q)
                        paths.append(str(q))
                    ans = self.qwen.query(prompt, paths, n)
                    return ans["text"], ans["seconds"]

                box, dlog = detect_verify(generate, Image.fromarray(snap["image"]), snap["full"], obj, CROP,
                                          snap["full"].shape[0] / CROP["size"])
                log.update(qwen_text=json.dumps({"bbox_2d": box}) if box else "none", qwen_seconds=dlog["seconds"],
                           image=str(p), detect_text=dlog["detect_text"], verify_text=dlog.get("verify_text"),
                           n_cands=dlog["n_cands"])
            else:
                ans = self.qwen.query(PROMPT.format(obj=obj, instruction=snap["instruction"]), [str(p)], 80)
                box = parse_bbox(ans["text"])
                log.update(qwen_text=ans["text"], qwen_seconds=ans["seconds"], image=str(p))
            if box is None:
                return {**log, "name": "continue", "parsed": False}
            cam = snap["cam"]
            W, H = cam.get("w", cam["size"]), cam.get("h", cam["size"])
            b = np.array(box) * (np.array([W, H, W, H]) / 1000.0 if self.coords == "norm1000" else 1.0)
            loc = locate_box_model(cam, b)
            xy, z_grasp = loc["xy"], grasp_z_from_height(loc["height"])
            log.update(parsed=True, bbox_px=b.tolist(), est_height=loc["height"],
                       est_err_cm=float(np.linalg.norm(np.array(xy) - np.array(gt[:2])) * 100) if gt else None)
        x, y = float(xy[0]), float(xy[1])
        if self.mode == "hover":
            return {**log, "name": "hover_at", "params": {"x": x, "y": y, "z": z_grasp + HOVER_ABOVE}}
        return {**log, "name": "pick_at",
                "params": {"x": x, "y": y, "z_grasp": z_grasp, "z_hover": z_grasp + HOVER_ABOVE}}
