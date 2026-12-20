"""Qwen picks one recovery primitive after the detector raises an alarm.

The model sees the same two camera images the VLA sees (fixed camera rotated 180 degrees, wrist camera),
the instruction, the detector's evidence and the earlier recoveries in this episode. It never sees
object coordinates. Image directions were mapped to robot axes by projecting the robot frame into the
rotated agentview image: image-left = +y, image-right = -y, image-down = +x, image-up = -x.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ALARM_TEXT = {
    "repeat_empty": "the gripper closed on nothing twice in a row",
    "close_loop": "the gripper has opened and closed six times without picking anything up",
    "slip": "the object slipped out of the gripper while it was being carried",
}
SHIFT = {
    "left": (0.0, 0.03),
    "right": (0.0, -0.03),
    "down": (0.03, 0.0),
    "up": (-0.03, 0.0),
}

PROMPT = """You supervise a robot arm that is executing: "{instruction}".
A low-level policy controls the arm. A monitor reports that {alarm}.
Image 1: fixed camera (the robot base is at the top). Image 2: camera on the gripper.
Earlier recoveries in this attempt: {history}. A new alarm means the last maneuver did not resolve the problem. Avoid repeating that motion.

Choose ONE recovery, then the policy takes over again:
- return_home: open the gripper and move back to the starting pose, so the policy restarts its approach.
- lift_open: open the gripper and rise 10 cm, keeping the current position.
- shift: open, rise 8 cm and move 3 cm in an image direction (left, right, up, down in image 1) to approach the object from a better place.
- continue: do nothing; the policy keeps trying.
- stop: give up and ask a human for help.

Reply with JSON only, e.g. {{"action": "shift", "direction": "left", "reason": "..."}}"""


class QwenChooser:
    def __init__(self, model_dir: str, log_dir: str | None = None):
        env = dict(os.environ)
        # the Qwen process must not see the LaST-R1 transformers fork
        env["PYTHONPATH"] = ":".join(
            p for p in env.get("PYTHONPATH", "").split(":") if "LaST-R1" not in p
        )
        # QWEN_GPUS="1,2": positions in the job's visible GPU list for Qwen (e.g. 27B FP16 sharded over
        # two V100s while LaST-R1 keeps GPU 0). Unset: share the first visible GPU.
        if os.environ.get("QWEN_GPUS"):
            visible = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
            idx = [int(i) for i in os.environ["QWEN_GPUS"].split(",")]
            env["CUDA_VISIBLE_DEVICES"] = ",".join(
                visible[i] if visible != [""] else str(i) for i in idx
            )
        py = os.environ.get("QWEN_PYTHON", "python")
        self.proc = subprocess.Popen(
            [py, "-u", "-m", "robopilot.recovery.qwen_server", model_dir],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        ready = json.loads(self.proc.stdout.readline())
        print("Qwen server ready", ready, flush=True)
        self.dir = (
            Path(log_dir or tempfile.mkdtemp(prefix="qwen_chooser_"))
            / os.urandom(8).hex()
        )
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = 0

    def choose(self, obs: dict, alarm: dict, history: list, k: int) -> dict:
        self.n += 1
        paths = []
        for name in ("image", "wrist"):
            p = self.dir / f"req{self.n:05d}_{name}.png"
            Image.fromarray(obs[name]).save(p)
            paths.append(str(p))
        hist = (
            "none"
            if not history
            else "; ".join(
                f"{h['name']} ({h.get('params', {})}) after {h['alarm']}"
                for h in history
            )
        )
        prompt = PROMPT.format(
            instruction=obs["instruction"],
            alarm=ALARM_TEXT.get(alarm["type"], alarm["type"]),
            history=hist,
        )
        self.proc.stdin.write(
            json.dumps({"id": self.n, "prompt": prompt, "images": paths}) + "\n"
        )
        self.proc.stdin.flush()
        ans = json.loads(self.proc.stdout.readline())
        choice = parse(ans["text"])
        cmd = {
            "name": choice["name"],
            "params": choice.get("params", {}),
            "reason": alarm["type"],
            "chooser": "qwen",
            "qwen_text": ans["text"],
            "qwen_seconds": ans["seconds"],
            "parsed": choice["parsed"],
        }
        cmd["images"] = paths
        return cmd

    def query(self, prompt: str, paths: list[str], max_new_tokens: int = 160) -> dict:
        """Any prompt with images; returns {"text", "seconds"}."""
        self.n += 1
        self.proc.stdin.write(json.dumps({"id": self.n, "prompt": prompt, "images": paths,
                                          "max_new_tokens": max_new_tokens}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=60)


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    act = str(d.get("action", "")).strip().lower()
    if act == "shift":
        direction = str(d.get("direction", "")).strip().lower()
        if direction in SHIFT:
            dx, dy = SHIFT[direction]
            return {
                "name": "shift_approach",
                "params": {"dx": dx, "dy": dy},
                "direction": direction,
                "parsed": True,
            }
    if act in ("return_home", "lift_open", "continue", "stop"):
        return {"name": act, "parsed": True}
    return {"name": "return_home", "parsed": False}  # fallback, counted in the logs
