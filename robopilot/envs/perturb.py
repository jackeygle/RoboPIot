"""Controlled perturbations for the failure-recovery pilot.

grasp_offset  At the first grasp attempt (first open -> close gripper command),
              the arm is pushed sideways by `offset_cm` over `steps` control steps
              with the gripper held open; the policy's close command then lands
              beside the object. Models an execution error at grasp time.
              Direction is fixed per (task, trial) so every strategy sees the same push.
slip_force    The first time the target is lifted `lift_cm` above its start height,
              a downward force of `force_n` newtons acts on it for `steps` control
              steps. Models a weak grip / knock during transport.
slip_friction Same trigger; the target's friction is scaled by `scale` for `steps`.

Triggers read privileged simulator state (object pose); the policy only sees
the consequences through images and proprioception.
"""
from __future__ import annotations

import hashlib

import numpy as np

OSC_POS_SCALE = 0.05  # metres per unit action per control step (robosuite OSC_POSE output_max)


def _direction(spec) -> np.ndarray:
    h = hashlib.sha256(f"{spec['task_id']}-{spec['trial_id']}-{spec.get('perturb_seed', 0)}".encode()).digest()
    ang = int.from_bytes(h[:4], "little") / 2**32 * 2 * np.pi
    return np.array([np.cos(ang), np.sin(ang)])


class GraspOffset:
    def __init__(self, env, target, spec, offset_cm=4.0, steps=4):
        self.dir = _direction(spec)
        self.per_step = (offset_cm / 100.0) / (OSC_POS_SCALE * steps)
        self.steps = steps
        self.left = 0
        self.done = False
        self.prev_grip = -1.0
        self.params = {"offset_cm": offset_cm, "steps": steps, "direction_xy": self.dir.round(3).tolist()}

    def before_step(self, t, a):
        ev = []
        if not self.done and self.prev_grip < 0 < a[-1]:
            self.done = True
            self.left = self.steps
            ev.append({"type": "perturb_start", "kind": "grasp_offset", "t": t, **self.params})
        self.prev_grip = a[-1]
        if self.left > 0:
            a = a.copy()
            a[:2] += self.dir * self.per_step
            a[2] = max(a[2], 0.0)  # do not drive into the table while being pushed
            a[-1] = -1.0
            self.left -= 1
            if self.left == 0:
                ev.append({"type": "perturb_end", "kind": "grasp_offset", "t": t})
        return a, ev

    def after_step(self, t, obs):
        return []


class _LiftTriggered:
    kind = ""

    def __init__(self, env, target, spec, lift_cm=4.0, steps=10):
        self.sim = env.env.sim
        self.target = target
        self.body = self.sim.model.body_name2id(f"{target}_main")
        self.z0 = None
        self.lift = lift_cm / 100.0
        self.steps = steps
        self.left = 0
        self.done = False

    def before_step(self, t, a):
        return a, []

    def after_step(self, t, obs):
        z = obs[f"{self.target}_pos"][2]
        if self.z0 is None:
            self.z0 = z
        ev = []
        if not self.done and z > self.z0 + self.lift:
            self.done = True
            self.left = self.steps
            self._apply()
            ev.append({"type": "perturb_start", "kind": self.kind, "t": t, **self.params})
        elif self.left > 0:
            self.left -= 1
            if self.left == 0:
                self._clear()
                ev.append({"type": "perturb_end", "kind": self.kind, "t": t})
        return ev


class SlipForce(_LiftTriggered):
    kind = "slip_force"

    def __init__(self, env, target, spec, force_n=10.0, lift_cm=4.0, steps=10):
        super().__init__(env, target, spec, lift_cm, steps)
        self.force = force_n
        self.params = {"force_n": force_n, "lift_cm": lift_cm, "steps": steps}

    def _apply(self):
        self.sim.data.xfrc_applied[self.body, 2] = -self.force

    def _clear(self):
        self.sim.data.xfrc_applied[self.body, :] = 0.0


class SlipFriction(_LiftTriggered):
    kind = "slip_friction"

    def __init__(self, env, target, spec, scale=0.05, lift_cm=4.0, steps=10):
        super().__init__(env, target, spec, lift_cm, steps)
        self.scale = scale
        self.geoms = np.where(self.sim.model.geom_bodyid == self.body)[0]
        self.orig = self.sim.model.geom_friction[self.geoms].copy()
        self.params = {"scale": scale, "lift_cm": lift_cm, "steps": steps}

    def _apply(self):
        self.sim.model.geom_friction[self.geoms] = self.orig * self.scale

    def _clear(self):
        self.sim.model.geom_friction[self.geoms] = self.orig


KINDS = {"grasp_offset": GraspOffset, "slip_force": SlipForce, "slip_friction": SlipFriction}


def make_perturbation(cfg, env, target, spec):
    if not cfg or cfg.get("kind") in (None, "none"):
        return None
    params = {k: v for k, v in cfg.items() if k != "kind"}
    return KINDS[cfg["kind"]](env, target, spec, **params)
