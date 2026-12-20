"""Held-out LIBERO-Object initial states: move the target object inside the region its own task declares.

Finding (2026-12-17): across the 50 official init states of a LIBERO-Object task, the target object
moves 0-1 cm and never rotates; it always sits at the centre of the task's `target_object_region`
(a 5 x 5 cm box in the BDDL file). LaST-R1 was also RL-trained on exactly these 50 states.
Here, official state k is copied and only the target's x, y are shifted by a uniform offset in
[-r, r] cm per axis (r = 2.5 covers the declared region; r = 5 doubles it). A draw is rejected if the
target ends closer than `min_gap_cm` to any other object or fails to settle upright.

  python -m robopilot.envs.make_region_inits --tasks 0,7,8 --radius 2.5 --out configs/region_inits/r2.5
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--tasks", default="0,7,8")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--radius", type=float, default=2.5, help="cm, half-width of the uniform square offset")
    ap.add_argument("--min-gap-cm", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv
    from robopilot.eval_vla import parse_range

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()[a.suite]()
    meta = {"radius_cm": a.radius, "min_gap_cm": a.min_gap_cm, "seed": a.seed, "tasks": {}}
    for task_id in parse_range(a.tasks):
        task = suite.get_task(task_id)
        env = ControlEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file),
                         use_camera_obs=False, has_renderer=False, has_offscreen_renderer=False)
        env.reset()
        official = torch.load(os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file),
                              weights_only=False)
        tgt = [o for o in env.env.obj_of_interest if not o.startswith("basket")][0]
        model = env.sim.model
        qadr = model.get_joint_qpos_addr(f"{tgt}_joint0")[0]
        others = [model.body_name2id(n) for n in (model.body_id2name(b) for b in range(model.nbody))
                  if n.endswith("_main") and not n.startswith(tgt)]
        bid = model.body_name2id(f"{tgt}_main")
        rng = np.random.default_rng(a.seed + 1000 * task_id)
        states, offsets, rejects = [], [], 0
        def place(k, off):
            env.set_init_state(official[k])
            qpos = env.sim.data.qpos.copy()
            qpos[qadr:qadr + 2] += off
            env.sim.data.qpos[:] = qpos
            env.sim.forward()
            p = env.sim.data.xpos[bid].copy()
            gap = min(np.linalg.norm(env.sim.data.xpos[o][:2] - p[:2]) for o in others) * 100
            for _ in range(50):          # passive settling, compared against the unshifted official state
                env.sim.step()
            zaxis = env.sim.data.xmat[bid].reshape(3, 3)[:, 2].copy()
            return qpos, gap, zaxis, env.sim.data.xpos[bid] - p

        for k in range(a.n):
            _, _, z_ref, d_ref = place(k, np.zeros(2))
            while True:
                off = rng.uniform(-a.radius, a.radius, size=2) / 100.0
                qpos, gap, zaxis, d = place(k, off)
                tilt = np.degrees(np.arccos(np.clip(zaxis @ z_ref, -1, 1)))
                if gap >= a.min_gap_cm and tilt < 5 and np.linalg.norm(d - d_ref) < 0.01:
                    break
                rejects += 1
                if rejects > 200 * a.n:
                    raise RuntimeError(f"task {task_id}: too many rejected placements")
            env.sim.data.qpos[:] = qpos       # store the unsettled-but-valid placement, like the official states
            env.sim.data.qvel[:] = 0
            env.sim.forward()
            states.append(env.get_sim_state().copy())
            offsets.append((off * 100).round(2).tolist())
        np.save(out / f"{a.suite}_task{task_id}.npy", np.stack(states))
        meta["tasks"][task_id] = {"target": tgt, "offsets_cm": offsets, "rejected_draws": rejects}
        print(task_id, tgt, "rejected draws", rejects, flush=True)
        env.close()
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
