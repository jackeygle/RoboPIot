"""LIBERO environment worker process.

One process per environment. The parent sends commands over a Pipe:
  ("reset", spec)   -> {"instruction", "image", "wrist", "state"}
  ("step", actions) -> {"image", "wrist", "state", "active", "complete", "finish_step", "events"}
  ("close", None)   -> writes the episode files and returns the episode summary

Episode reset follows the LaST-R1 / OpenVLA LIBERO protocol: env.seed(0),
reset, set_init_state(official init state), then `num_steps_wait` no-op steps.
Model actions arrive with gripper in {0,1}; conversion to LIBERO's convention
(-1 open, +1 close) happens here, as in the authors' env_worker.

Perturbations (robopilot.envs.perturb) are applied inside the worker. Their
triggers may read privileged simulator state; nothing privileged is returned to
the policy except through the rendered images and proprioception.
"""

from __future__ import annotations

import os
import time
import traceback
from pathlib import Path


def _setup_render(render: str, gpu_id: str | None):
    if render == "mesa":
        os.environ.update(
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
            LIBGL_DRIVERS_PATH="/usr/lib64/dri",
            GALLIUM_DRIVER="llvmpipe",
            LIBGL_ALWAYS_SOFTWARE="1",
            LP_NUM_THREADS=os.environ.get("RENDER_THREADS", "1"),
        )
    else:  # hardware EGL on the job's GPU
        os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
        if gpu_id is not None:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = gpu_id


def worker_main(conn, render: str, gpu_id: str | None):
    _setup_render(render, gpu_id)
    import numpy as np
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    from robopilot.controllers.primitives import PRIMITIVES
    from robopilot.envs.perturb import make_perturbation
    from robopilot.monitoring.detector import Detector
    from robopilot.vla.last_r1 import to_env_action

    env = None
    ep = None

    def observe(obs):
        img = np.ascontiguousarray(
            obs["agentview_image"][::-1, ::-1]
        )  # get_libero_image: rotate 180
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        state = {
            "eef_pos": obs["robot0_eef_pos"].tolist(),
            "eef_quat": obs["robot0_eef_quat"].tolist(),
            "gripper_qpos": obs["robot0_gripper_qpos"].tolist(),
        }
        return img, wrist, state

    def object_positions(obs):
        return {
            k[:-4]: obs[k].tolist()
            for k in obs
            if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k
        }

    def execute(env_a, phase):
        """One simulator step with logging; returns observation pieces and perturbation events."""
        obs, reward, done, _ = env.step(np.asarray(env_a).tolist())
        ev = (
            ep["pert"].after_step(ep["finish_step"], obs)
            if ep["pert"] is not None
            else []
        )
        img, wrist, state = observe(obs)
        ep["frames"].append(img)
        ep["wrist_frames"].append(wrist)
        ep["log"].append(
            {
                "t": ep["finish_step"],
                "phase": phase,
                "action": np.asarray(env_a).tolist(),
                "reward": float(reward),
                "done": bool(done),
                **state,
                "objects": object_positions(obs),
            }
        )
        ep["state"] = state
        ep["last_obs"] = (img, wrist, state)
        ep["finish_step"] += 1
        if done or ep["finish_step"] >= ep["spec"]["max_steps"]:
            ep["active"] = False
            ep["complete"] = bool(done)
        return img, wrist, state, ev

    def send_step(img, wrist, state, events, alarm):
        for e in events:
            e.setdefault("t", ep["finish_step"])
        ep["events"] += events
        conn.send(
            {
                "image": img,
                "wrist": wrist,
                "state": state,
                "active": ep["active"],
                "complete": ep["complete"],
                "finish_step": ep["finish_step"],
                "events": events,
                "alarm": alarm,
            }
        )

    while True:
        cmd, arg = conn.recv()
        try:
            if cmd == "reset":
                spec = arg
                suite = benchmark.get_benchmark_dict()[spec["suite"]]()
                task = suite.get_task(spec["task_id"])
                inits = torch.load(
                    os.path.join(
                        get_libero_path("init_states"),
                        task.problem_folder,
                        task.init_states_file,
                    ),
                    weights_only=False,  # official LIBERO files predate weights_only
                )
                init_state = inits[spec["trial_id"]]
                if spec.get(
                    "init_dir"
                ):  # held-out states, e.g. configs/region_inits/r2.5
                    init_state = np.load(
                        Path(spec["init_dir"])
                        / f"{spec['suite']}_task{spec['task_id']}.npy"
                    )[spec["trial_id"]]
                if env is not None:
                    env.close()
                env = OffScreenRenderEnv(
                    bddl_file_name=os.path.join(
                        get_libero_path("bddl_files"),
                        task.problem_folder,
                        task.bddl_file,
                    ),
                    camera_heights=256,
                    camera_widths=256,
                )
                env.seed(0)
                env.reset()
                obs = env.set_init_state(init_state)
                for _ in range(spec.get("num_steps_wait", 10)):
                    obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                targets = [
                    o for o in env.env.obj_of_interest if not o.startswith("basket")
                ]
                pert = make_perturbation(
                    spec.get("perturb"), env, targets[0] if targets else None, spec
                )
                img, wrist, state = observe(obs)
                ep = {
                    "spec": spec,
                    "instruction": task.language,
                    "target": targets[0] if targets else None,
                    "frames": [img],
                    "wrist_frames": [wrist],
                    "log": [],
                    "events": [],
                    "finish_step": 0,
                    "active": True,
                    "complete": False,
                    "pert": pert,
                    "t0": time.time(),
                    "obj0": object_positions(obs),
                    "det": Detector() if spec.get("monitor") else None,
                    "home": state,
                    "state": state,
                    "recoveries": [],
                }
                ep["last_obs"] = (img, wrist, state)
                conn.send(
                    {
                        "instruction": task.language,
                        "image": img,
                        "wrist": wrist,
                        "state": state,
                    }
                )

            elif cmd == "snapshot":
                # A still from the fixed camera at higher resolution, plus its calibration. No physics step.
                from robopilot.perception.camera import camera_params, crop_params

                size = int(arg.get("size", 1024))
                sim = env.env.sim
                still = sim.render(camera_name="agentview", height=size, width=size)[::-1]
                cam = camera_params(sim, "agentview", size)
                c = arg.get("crop")  # fixed workspace crop {x0, y0, w, h}
                if c:
                    still = still[c["y0"]:c["y0"] + c["h"], c["x0"]:c["x0"] + c["w"]]
                    cam = crop_params(cam, c["x0"], c["y0"], c["w"], c["h"])
                still = np.ascontiguousarray(still)
                full = None
                if arg.get("hires"):  # uncropped larger still for close-up crops
                    n = int(arg["hires"])
                    full = np.ascontiguousarray(sim.render(camera_name="agentview", height=n, width=n)[::-1])
                objs = ep["log"][-1]["objects"] if ep["log"] else ep["obj0"]
                conn.send({"image": still, "full": full, "cam": cam,
                           "target": ep["target"], "target_pos": objs.get(ep["target"]),
                           "instruction": ep["instruction"]})

            elif cmd == "step":
                actions = arg  # (chunk, 7) model actions, gripper in {0,1}
                events, alarm = [], None
                for a in actions:
                    env_a = to_env_action(np.asarray(a, dtype=np.float64))
                    if ep["pert"] is not None:
                        env_a, ev = ep["pert"].before_step(ep["finish_step"], env_a)
                        events += ev
                    img, wrist, state, ev = execute(env_a, "policy")
                    events += ev
                    if ep["det"] is not None:
                        gap = state["gripper_qpos"][0] - state["gripper_qpos"][1]
                        alarm = ep["det"].update(
                            ep["finish_step"] - 1, float(env_a[-1]), gap
                        )
                        if alarm:
                            events.append({"type": "alarm", **alarm})
                            if not ep["spec"].get("intervene"):
                                ep[
                                    "det"
                                ].reset_counts()  # monitor-only: next alarm needs fresh evidence
                    if not ep["active"] or (alarm and ep["spec"].get("intervene")):
                        break
                send_step(
                    img,
                    wrist,
                    state,
                    events,
                    alarm if ep["spec"].get("intervene") else None,
                )

            elif cmd == "primitive":
                name, params = arg["name"], arg.get("params", {})
                t_start = ep["finish_step"]
                events = []
                img, wrist, state = ep["last_obs"]
                if name == "continue":  # no motion: hand straight back to the policy
                    pass
                elif name != "stop":
                    gen = PRIMITIVES[name](
                        lambda ep=ep: ep["state"], ep["home"], **params
                    )
                    for env_a in gen:
                        img, wrist, state, ev = execute(
                            np.asarray(env_a, dtype=np.float64), "recovery:" + name
                        )
                        events += ev
                        if not ep["active"]:
                            break
                else:
                    ep["active"] = False
                    ep["stopped"] = True
                if ep["det"] is not None:
                    ep["det"].reset_counts()
                rec = {
                    **arg,
                    "type": "recovery",
                    "name": name,
                    "params": params,
                    "t": t_start,
                    "t_end": ep["finish_step"],
                }
                ep["recoveries"].append(rec)
                events.append(rec)
                send_step(img, wrist, state, events, None)

            elif cmd == "close":
                summary = _write_episode(ep, arg) if ep is not None else None
                ep = None
                conn.send(summary)

            elif cmd == "shutdown":
                if env is not None:
                    env.close()
                conn.send(None)
                return
        except Exception as e:  # noqa: BLE001 - report and keep the worker alive for the next episode
            conn.send(
                {
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(),
                }
            )


def _write_episode(ep, extra: dict):
    from robopilot.episodes import commit
    from robopilot.recovery.policy import is_motion

    out = Path(extra["out_dir"])
    spec = ep["spec"]
    motions = sum(is_motion(e) for e in ep["recoveries"])
    stopped = ep.get("stopped", False)
    stop_reason = (
        "success"
        if ep["complete"]
        else (
            "budget_exhausted"
            if ep["recoveries"][-1]["chooser"] == "budget"
            else "requested_stop"
        )
        if stopped
        else "step_limit"
    )
    summary = {
        "suite": spec["suite"],
        "task_id": spec["task_id"],
        "trial_id": spec["trial_id"],
        "instruction": ep["instruction"],
        "target": ep["target"],
        "perturb": spec.get("perturb"),
        "success": ep["complete"],
        "finish_step": ep["finish_step"],
        "max_steps": spec["max_steps"],
        "sim_wall_seconds": round(time.time() - ep["t0"], 2),
        "events": ep["events"],
        "recoveries": motions,
        "stopped": stopped,
        "stop_reason": stop_reason,
        "decisions": sum(e["chooser"] != "budget" for e in ep["recoveries"]),
        "num_steps_wait": spec["num_steps_wait"],
        **{k: v for k, v in extra.items() if k != "out_dir"},
    }
    return commit(
        out,
        summary,
        [{"t": -1, "objects": ep["obj0"]}, *ep["log"]],
        zip(ep["frames"], ep["wrist_frames"], strict=True),
    )
