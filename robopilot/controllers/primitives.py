"""Scripted recovery primitives, executed with LIBERO's OSC_POSE delta actions.

Each primitive is a generator of 7-D LIBERO actions (gripper -1 open, +1 close) computed
from the current end-effector pose only (proprioception). The worker runs it step by step
and hands control back to the VLA when it finishes.

  return_home     open, rise to a safe height, then go to the pose recorded at episode start
                  (every VLA rollout starts there, so this returns the policy to familiar states)
  lift_open       open and rise 10 cm, keep orientation
  shift_approach  open, rise 8 cm, move dx, dy (metres) sideways
  hover_at        open, go above (x, y) at a safe height, descend to z; start orientation
  pick_at         hover_at(x, y, z_hover), descend to z_grasp, close, lift 10 cm (gripper stays closed)
The (x, y, z) targets come from the camera (or, for the diagnostic arm only, the simulator).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

POS_SCALE = 0.05   # OSC_POSE output_max for position (m per unit action)
ROT_SCALE = 0.5    # OSC_POSE output_max for rotation (rad per unit action)


def _pos_action(cur, target, gain=1.0):
    return np.clip(gain * (np.asarray(target) - np.asarray(cur)) / POS_SCALE, -1, 1)


def _rot_action(cur_quat_xyzw, target_quat_xyzw, gain=1.0):
    err = R.from_quat(target_quat_xyzw) * R.from_quat(cur_quat_xyzw).inv()
    return np.clip(gain * err.as_rotvec() / ROT_SCALE, -1, 1)


def _move(state_fn, target_pos, target_quat=None, tol=0.01, max_steps=40, settle_open=True):
    for _ in range(max_steps):
        s = state_fn()
        pos, quat = np.asarray(s["eef_pos"]), np.asarray(s["eef_quat"])
        if np.linalg.norm(np.asarray(target_pos) - pos) < tol and (
            target_quat is None or (R.from_quat(target_quat) * R.from_quat(quat).inv()).magnitude() < 0.05
        ):
            return
        a = np.zeros(7)
        a[:3] = _pos_action(pos, target_pos)
        if target_quat is not None:
            a[3:6] = _rot_action(quat, target_quat)
        a[6] = -1.0 if settle_open else 1.0
        yield a


def _open(n=5):
    for _ in range(n):
        a = np.zeros(7)
        a[6] = -1.0
        yield a


def return_home(state_fn, home, safe_z_gain=0.08):
    yield from _open()
    s = state_fn()
    up = np.array(s["eef_pos"], dtype=float)
    up[2] = max(up[2] + safe_z_gain, home["eef_pos"][2] - 0.02)
    yield from _move(state_fn, up, max_steps=30)
    yield from _move(state_fn, home["eef_pos"], home["eef_quat"], max_steps=60)


def lift_open(state_fn, home, dz=0.10):
    yield from _open()
    s = state_fn()
    up = np.array(s["eef_pos"], dtype=float)
    up[2] += dz
    yield from _move(state_fn, up, max_steps=30)


def shift_approach(state_fn, home, dx=0.0, dy=0.03, dz=0.08):
    yield from _open()
    s = state_fn()
    up = np.array(s["eef_pos"], dtype=float)
    up[2] += dz
    yield from _move(state_fn, up, max_steps=30)
    side = up + np.array([dx, dy, 0.0])
    yield from _move(state_fn, side, max_steps=30)


def hover_at(state_fn, home, x, y, z):
    yield from _open()
    q = home["eef_quat"]
    cur = np.array(state_fn()["eef_pos"], dtype=float)
    safe = max(cur[2], z)
    yield from _move(state_fn, [cur[0], cur[1], safe], q, max_steps=30)
    yield from _move(state_fn, [x, y, safe], q, tol=0.008, max_steps=60)
    yield from _move(state_fn, [x, y, z], q, tol=0.008, max_steps=40)


def pick_at(state_fn, home, x, y, z_grasp, z_hover, lift=0.10, close_steps=15):
    yield from hover_at(state_fn, home, x, y, z_hover)
    q = home["eef_quat"]
    yield from _move(state_fn, [x, y, z_grasp], q, tol=0.006, max_steps=40)
    for _ in range(close_steps):
        a = np.zeros(7)
        a[6] = 1.0
        yield a
    up = np.array(state_fn()["eef_pos"], dtype=float)
    up[2] += lift
    yield from _move(state_fn, up, q, max_steps=40, settle_open=False)


PRIMITIVES = {"return_home": return_home, "lift_open": lift_open, "shift_approach": shift_approach,
              "hover_at": hover_at, "pick_at": pick_at}
