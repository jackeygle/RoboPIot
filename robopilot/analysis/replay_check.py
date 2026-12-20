"""Replay logged environment actions, including shifted initial states and physical perturbations."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def reset_for_replay(env, *, rendering):
    """Match the extra mj_forward performed by robosuite 1.4 offscreen startup."""
    if rendering:
        env.reset()
        return
    # In a hard reset, the simulator has just been recreated when _reset_internal
    # runs. Forwarding before or after env.reset() would update the wrong state.
    base = env.env
    original = base._reset_internal

    def with_camera_forward():
        base.sim.forward()
        return original()

    base._reset_internal = with_camera_forward
    try:
        env.reset()
    finally:
        base._reset_internal = original


def check(ep_dir: str, *, video_dir=None) -> dict:
    if video_dir:
        from robopilot.envs.libero_worker import _setup_render

        _setup_render("mesa", None)
    import numpy as np
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    from robopilot.envs.perturb import make_perturbation

    d = Path(ep_dir)
    ep = json.loads((d / "episode.json").read_text())
    initial, *rows = [
        json.loads(l) for l in (d / "steps.jsonl").read_text().splitlines()
    ]
    result = {
        "name": ep["name"],
        "logged_success": ep["success"],
        "ok": False,
        "replay_success": None,
        "max_target_error_mm": 0.0,
    }

    def failed(i, why):
        return dict(result, first_mismatch_step=i, reason=why)

    if not rows or len(rows) != ep["finish_step"] or initial["t"] != -1:
        return failed(-1, "incomplete log")
    task = benchmark.get_benchmark_dict()[ep["suite"]]().get_task(ep["task_id"])
    if ep.get("init_dir"):
        inits = np.load(
            Path(ep["init_dir"]) / f"{ep['suite']}_task{ep['task_id']}.npy",
            allow_pickle=False,
        )
    else:
        inits = torch.load(
            os.path.join(
                get_libero_path("init_states"),
                task.problem_folder,
                task.init_states_file,
            ),
            weights_only=False,
        )
    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    frames = []

    def record(obs):
        if video_dir:
            frames.append(
                np.concatenate(
                    [
                        obs[k][::-1, ::-1]
                        for k in ("agentview_image", "robot0_eye_in_hand_image")
                    ],
                    axis=1,
                )
            )

    if video_dir:
        from libero.libero.envs import OffScreenRenderEnv

        env = OffScreenRenderEnv(
            bddl_file_name=bddl, camera_heights=256, camera_widths=256
        )
    else:
        env = ControlEnv(
            bddl_file_name=bddl,
            use_camera_obs=False,
            has_renderer=False,
            has_offscreen_renderer=False,
        )
    try:
        env.seed(0)
        reset_for_replay(env, rendering=bool(video_dir))
        env.set_init_state(inits[ep["trial_id"]])
        for _ in range(ep.get("num_steps_wait", 10)):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        record(obs)
        target = ep["target"]
        key = f"{target}_pos"
        if target and not np.allclose(
            obs[key], initial["objects"][target], rtol=0, atol=1e-6
        ):
            return failed(-1, "target initial pose")
        # Grasp offsets are already in the logged commands. Force/friction are
        # simulator-side changes applied *after* the triggering simulation step.
        perturb = ep.get("perturb") or {}
        external = perturb.get("kind") in ("slip_force", "slip_friction")
        if not external and perturb.get("kind", "none") not in ("none", "grasp_offset"):
            return failed(-1, "unknown perturbation")
        effect = make_perturbation(perturb, env, target, ep) if external else None
        actual = []
        for i, r in enumerate(rows):
            obs, reward, done, _ = env.step(r["action"])
            record(obs)
            if effect:
                actual.extend(effect.after_step(i, obs))
            if (
                i != r["t"]
                or not np.isclose(reward, r["reward"])
                or bool(done) != r["done"]
                or (done and i + 1 < len(rows))
            ):
                return failed(i, "time, reward or termination")
            if target:
                mm = float(np.linalg.norm(obs[key] - r["objects"][target])) * 1000
                if not np.isfinite(mm):
                    return failed(i, "invalid position")
                result["max_target_error_mm"] = max(result["max_target_error_mm"], mm)
                if mm > 0.01:
                    result.setdefault("first_pose_drift_step", i)
        if external and actual != [
            e for e in ep["events"] if e["type"] in ("perturb_start", "perturb_end")
        ]:
            return failed(i, "perturbation events")
        if bool(done) != ep["success"] or (
            not done and not ep.get("stopped") and len(rows) != ep["max_steps"]
        ):
            return failed(i, "summary or unexplained termination")
        if video_dir:
            import imageio.v2 as imageio

            video_dir.mkdir(parents=True, exist_ok=True)
            dest = video_dir / (d.name + ".replayed.mp4")
            tmp = dest.with_suffix(".partial.mp4")
            with imageio.get_writer(
                tmp, fps=20, quality=7, ffmpeg_params=["-threads", "1"]
            ) as writer:
                for frame in frames:
                    writer.append_data(frame)
            from imageio_ffmpeg import count_frames_and_secs

            if count_frames_and_secs(tmp)[0] != len(rows) + 1:
                raise OSError(f"Invalid frame count for {tmp}")
            tmp.replace(dest)
            result["video"] = str(dest)
        return dict(result, ok=True, replay_success=bool(done))
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--video-dir",
        type=Path,
        help="Render a separate CPU replay for each outcome match",
    )
    ap.add_argument(
        "--strict-pose",
        action="store_true",
        help="Also fail if any target position drifts by >0.01 mm",
    )
    ap.add_argument("--pattern", default="t*")
    ap.add_argument(
        "--blas-core",
        default="Zen",
        help="Triton A100/Milan logs use Zen. Pass auto to inherit the local OpenBLAS selection.",
    )
    a = ap.parse_args()
    # Must be set before the worker imports numpy or robosuite.
    if a.blas_core != "auto":
        os.environ["OPENBLAS_CORETYPE"] = a.blas_core
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    dirs = sorted(
        str(p) for p in a.run.glob(a.pattern) if (p / "episode.json").is_file()
    )
    if not dirs:
        ap.error("No episodes found")
    with ProcessPoolExecutor(a.workers) as ex:
        from functools import partial

        res = list(ex.map(partial(check, video_dir=a.video_dir), dirs))
    bad = [r for r in res if not r["ok"]]
    summary = {
        "episodes": len(res),
        "openblas_coretype": os.environ.get("OPENBLAS_CORETYPE", "auto"),
        "rendering": bool(a.video_dir),
        "videos": [r["video"] for r in res if "video" in r],
        "logged_success": sum(r["logged_success"] for r in res),
        "replay_verified_success": sum(bool(r["replay_success"]) for r in res),
        "mismatches": bad,
        "max_target_error_mm": max(r["max_target_error_mm"] for r in res),
        "pose_drift_over_0.01mm": [r for r in res if "first_pose_drift_step" in r],
        "strict_matches": sum(
            r["ok"] and "first_pose_drift_step" not in r for r in res
        ),
    }
    output = a.out or a.run / "replay_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=1) + "\n")
    print(output, len(res), "episodes,", len(bad), "mismatches", bad[:2])
    if bad or (a.strict_pose and summary["strict_matches"] != len(res)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
