"""Rule-based failure detector using only proprioception and the executed gripper command.

Thresholds were chosen on the development pilot (tasks 1-3, see docs/week1.md):
  - 10 steps after a close command, a finger gap below 1 cm means the grasp is empty
    (held objects: >= 1.2 cm, median 4.6 cm; empty: median 0.56 cm).
  - stuck:  2 empty grasps in a row, or 6 close commands since the last successful grasp
            (rapid open/close flicker never completes a 10-step close).
  - slip:   while holding, the gap falls below 1 cm and stays there for `slip_confirm` steps
            (confirmation avoids flagging the release into the basket right before success).
No object pose or other privileged state is read.
"""
from __future__ import annotations

from dataclasses import dataclass, field

GAP_EMPTY_M = 0.010
SETTLE_STEPS = 10


@dataclass
class Detector:
    empties_needed: int = 2
    closes_needed: int = 6
    slip_confirm: int = 8
    prev_cmd: float = -1.0
    close_start: int | None = None
    empties: int = 0
    closes: int = 0
    held: bool = False
    slip_since: int | None = None
    history: list = field(default_factory=list)

    def reset_counts(self):
        """Call after a recovery primitive so the next alarm needs fresh evidence."""
        self.empties = self.closes = 0
        self.held = False
        self.slip_since = None
        self.close_start = None
        self.prev_cmd = -1.0

    def update(self, t: int, gripper_cmd: float, finger_gap: float) -> dict | None:
        ev = None
        if self.prev_cmd < 0 < gripper_cmd:
            self.close_start = t
            self.closes += 1
        if gripper_cmd > 0 and self.close_start is not None and t - self.close_start == SETTLE_STEPS:
            if finger_gap < GAP_EMPTY_M:
                self.empties += 1
                self.history.append({"t": t, "type": "empty_grasp", "gap": round(finger_gap, 4)})
            else:
                self.held = True
                self.empties = self.closes = 0
                self.history.append({"t": t, "type": "grasp", "gap": round(finger_gap, 4)})
        if gripper_cmd < 0:
            self.held = False
            self.slip_since = None
        if self.held and gripper_cmd > 0 and finger_gap < GAP_EMPTY_M:
            if self.slip_since is None:
                self.slip_since = t
            elif t - self.slip_since >= self.slip_confirm:
                ev = {"type": "slip", "t": t, "since": self.slip_since}
                self.held = False
                self.slip_since = None
        elif self.slip_since is not None and finger_gap >= GAP_EMPTY_M:
            self.slip_since = None
        if ev is None and self.empties >= self.empties_needed:
            ev = {"type": "repeat_empty", "t": t, "empties": self.empties}
        if ev is None and self.closes >= self.closes_needed:
            ev = {"type": "close_loop", "t": t, "closes": self.closes}
        self.prev_cmd = gripper_cmd
        if ev:
            self.history.append(ev)
        return ev
