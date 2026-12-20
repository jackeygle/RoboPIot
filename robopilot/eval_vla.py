"""Batch evaluation of LaST-R1 on LIBERO with optional perturbations.

  python -m robopilot.eval_vla --out results/last_r1_v3/repro --tasks 0,7,8 --trials 0-49

Each episode writes <out>/<task>_<trial>[_<tag>]/{episode.json, steps.jsonl, rollout.mp4};
<out>/episodes.jsonl collects one line per finished episode and <out>/summary.json the counts.
Finished episodes are skipped on restart.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import deque
from pathlib import Path

from robopilot import episodes
from robopilot.recovery.policy import choose


def parse_range(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint", default="models/last_r1/LaST-R1-RL/last-r1-rl-libero_object"
    )
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--tasks", default="0,7,8")
    ap.add_argument("--trials", default="0-49")
    ap.add_argument("--parallel", type=int, default=16)
    # 320 = LaST-R1 authors' libero_object_max_steps (scripts/run_libero_rl_training.sh) and every
    # results/last_r1 run; pass 280 explicitly for PEAR-matched runs.
    ap.add_argument("--max-steps", type=int, default=320)
    ap.add_argument("--render", choices=["egl", "mesa"], default="egl")
    ap.add_argument(
        "--perturb",
        default="",
        help='JSON list of perturbation configs, e.g. [{"kind":"none"}]',
    )
    ap.add_argument("--video", choices=["all", "none"], default="all")
    ap.add_argument(
        "--strategy",
        choices=["none", "monitor", "fixed", "qwen", "hybrid", "reaim"],
        default="none",
        help="none: plain policy; monitor: logs only; fixed/qwen: recovery; hybrid: home then Qwen; reaim: home, locate target in camera, re-aim",
    )
    ap.add_argument(
        "--fixed-sequence",
        default="return_home,return_home",
        help="primitives used by the fixed strategy, one per recovery",
    )
    ap.add_argument("--max-recoveries", type=int, default=2)
    ap.add_argument("--reaim-source", choices=["qwen", "oracle"], default="qwen",
                    help="reaim: where the target position comes from (oracle = simulator, diagnostic only)")
    ap.add_argument("--reaim-mode", choices=["hover", "pick"], default="hover")
    ap.add_argument("--reaim-locator", choices=["single", "dv"], default="single",
                    help="single: one box query; dv: detect all objects, then verify on close-ups")
    ap.add_argument("--reaim-coords", choices=["norm1000", "pixel"], default="norm1000",
                    help="how Qwen's bbox numbers are read (chosen on the dev set)")
    ap.add_argument(
        "--repeat-override",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="replace a repeated recovery motion with another one (default: hybrid only)",
    )
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto")
    ap.add_argument(
        "--init-dir",
        default="",
        help="directory of <suite>_task<k>.npy held-out init states",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    if min(args.max_steps, args.parallel) < 1 or args.max_recoveries < 0:
        ap.error("Invalid step, parallel or recovery budget")
    if not set(args.fixed_sequence.split(",")) <= {
        "return_home",
        "lift_open",
        "shift_approach",
    }:
        ap.error("unknown fixed primitive")
    with episodes.run_lock(out):
        run(args, out)


def run(args, out):
    perturbs = json.loads(args.perturb) if args.perturb else [{"kind": "none"}]

    def tag(p):
        if p.get("kind", "none") == "none":
            return ""
        return "_" + "-".join(
            [p["kind"]] + [f"{k}{v}" for k, v in sorted(p.items()) if k != "kind"]
        )

    specs = deque()
    for p in perturbs:
        for task_id in parse_range(args.tasks):
            for trial_id in parse_range(args.trials):
                name = f"t{task_id}_s{trial_id:02d}{tag(p)}"
                specs.append(
                    {
                        "suite": args.suite,
                        "task_id": task_id,
                        "trial_id": trial_id,
                        "max_steps": args.max_steps,
                        "num_steps_wait": 10,
                        "init_dir": args.init_dir or None,
                        "monitor": args.strategy != "none",
                        "intervene": args.strategy
                        in ("fixed", "qwen", "hybrid", "reaim"),
                        "perturb": p if p.get("kind", "none") != "none" else None,
                        "name": name,
                    }
                )
    if not specs or len({s["name"] for s in specs}) != len(specs):
        raise ValueError("Empty or duplicate episode specifications")
    episodes.prepare(out, args, perturbs)
    pending, completed = episodes.resume(out, specs, args.video == "all")
    specs = deque(pending)
    print(f"{len(specs)} episodes to run", flush=True)
    if not specs:
        return

    import torch

    from robopilot.vla.last_r1 import LastR1Policy

    t_load = time.time()
    policy = LastR1Policy(args.checkpoint, dtype=args.dtype)
    print(
        f"model loaded in {time.time() - t_load:.1f}s on {torch.cuda.get_device_name(0)}",
        flush=True,
    )

    from robopilot.envs.libero_worker import worker_main

    ctx = mp.get_context("spawn")
    gpu_id = (
        os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        if args.render == "egl"
        else None
    )
    # MUJOCO_EGL_DEVICE_ID indexes visible devices
    gpu_id = "0" if gpu_id is not None else None
    n = min(args.parallel, len(specs))
    workers = []
    for _ in range(n):
        a, b = ctx.Pipe()
        p = ctx.Process(target=worker_main, args=(b, args.render, gpu_id), daemon=True)
        p.start()
        workers.append(
            {
                "conn": a,
                "proc": p,
                "spec": None,
                "obs": None,
                "calls": 0,
                "infer_s": 0.0,
            }
        )

    fixed_seq = args.fixed_sequence.split(",")
    chooser = None
    if args.strategy in ("qwen", "hybrid"):
        from robopilot.recovery.qwen_chooser import QwenChooser

        chooser = QwenChooser(
            os.environ["QWEN_MODEL"], log_dir=str(out / "qwen_requests")
        )

    reaim = None
    if args.strategy == "reaim":
        from robopilot.recovery.reaim import Reaim

        qwen = None
        if args.reaim_source == "qwen":
            from robopilot.recovery.qwen_chooser import QwenChooser

            qwen = chooser = QwenChooser(os.environ["QWEN_MODEL"], log_dir=str(out / "qwen_requests"))
        reaim = Reaim(args.reaim_source, args.reaim_mode, qwen, out / "reaim_stills", args.reaim_coords,
                      args.reaim_locator)

    def run_reaim(w, alarm):
        """return_home, still from the fixed camera, then hover_at / pick_at. Returns the last reply."""
        if len(w["recovery_log"]) >= args.max_recoveries:
            w["conn"].send(("primitive", {"name": "stop", "reason": "budget_exhausted", "chooser": "budget"}))
            return recv(w)
        w["recovery_log"].append({"name": "reaim", "alarm": alarm["type"]})
        w["conn"].send(("primitive", {"name": "return_home", "reason": alarm["type"], "chooser": "reaim"}))
        r = recv(w)
        if not r["active"]:
            return r
        from robopilot.recovery.reaim import SNAPSHOT

        w["conn"].send(("snapshot", {**SNAPSHOT, **({"hires": 2048} if args.reaim_locator == "dv" else {})}))
        snap = recv(w)
        cmd = reaim.plan(snap, w["spec"]["name"])
        cmd["reason"] = alarm["type"]
        w["conn"].send(("primitive", cmd))
        return recv(w)

    def choose_recovery(w, alarm):
        return choose(
            args.strategy,
            chooser,
            w["obs"],
            alarm,
            w["recovery_log"],
            fixed_seq,
            args.max_recoveries,
            args.repeat_override,
        )

    def start(w):
        if not specs:
            w["spec"] = None
            return
        w["spec"] = specs.popleft()
        w["conn"].send(("reset", w["spec"]))
        w["calls"], w["infer_s"], w["latent"] = 0, 0.0, []
        w["recovery_log"], w["call_times"] = [], []

    def recv(w):
        r = w["conn"].recv()
        if isinstance(r, dict) and "error" in r:
            raise RuntimeError(
                f"worker error on {w['spec']}: {r['error']}\n{r['traceback']}"
            )
        return r

    for w in workers:
        start(w)
    for w in workers:
        if w["spec"] is not None:
            w["obs"] = recv(w)

    t_start = time.time()
    done_count = 0
    infer_log = []
    torch.cuda.reset_peak_memory_stats()
    with open(out / "episodes.jsonl", "a") as fout:
        while any(w["spec"] is not None for w in workers):
            active = [w for w in workers if w["spec"] is not None]
            res = policy.act(
                [w["obs"]["image"] for w in active],
                [w["obs"]["instruction"] for w in active],
            )
            infer_log.append((len(active), res["seconds"]))
            for i, w in enumerate(active):
                w["calls"] += 1
                w["call_times"].append(
                    {
                        "start": w["obs"].get("finish_step", 0),
                        "seconds": res["seconds"],
                        "batch": len(active),
                    }
                )
                w["infer_s"] += res["seconds"] / len(active)
                w["latent"].append(int(res["latent_length"][i]))
                w["conn"].send(("step", res["actions"][i]))
            for w in active:
                r = recv(w)
                w["obs"].update({k: r[k] for k in ("image", "wrist", "state")})
                if r.get("alarm") and r["active"]:
                    if reaim is not None:
                        r = run_reaim(w, r["alarm"])
                    else:
                        cmd = choose_recovery(w, r["alarm"])
                        w["conn"].send(("primitive", cmd))
                        r = recv(w)
                    w["obs"].update({k: r[k] for k in ("image", "wrist", "state")})
                w["obs"]["finish_step"] = r["finish_step"]
                if not r["active"]:
                    extra = {
                        "out_dir": str(out / w["spec"]["name"]),
                        "policy": "LaST-R1",
                        "init_dir": args.init_dir or None,
                        "strategy": args.strategy,
                        "dtype": str(policy.dtype),
                        "checkpoint": args.checkpoint,
                        "policy_calls": w["calls"],
                        "call_times": w["call_times"],
                        "policy_seconds_share": round(w["infer_s"], 3),
                        "latent_length_mean": round(
                            sum(w["latent"]) / len(w["latent"]), 2
                        ),
                        "video": args.video == "all",
                        "name": w["spec"]["name"],
                    }
                    w["conn"].send(("close", extra))
                    summary = recv(w)
                    completed.append(summary)
                    fout.write(json.dumps(summary) + "\n")
                    fout.flush()
                    done_count += 1
                    el = time.time() - t_start
                    print(
                        f"[{done_count}] {summary['name']} success={summary['success']} steps={summary['finish_step']} "
                        f"events={len(summary['events'])} elapsed={el:.0f}s",
                        flush=True,
                    )
                    start(w)
                    if w["spec"] is not None:
                        w["obs"] = recv(w)

    if chooser:
        chooser.close()
    for w in workers:
        w["conn"].send(("shutdown", None))
        try:
            w["conn"].recv()
        except EOFError:
            pass
    stats = {
        "episodes_this_run": done_count,
        "wall_seconds": round(time.time() - t_start, 1),
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "policy_calls": len(infer_log),
        "mean_call_seconds_by_batch": {
            str(b): round(
                sum(s for bb, s in infer_log if bb == b)
                / max(1, sum(1 for bb, _ in infer_log if bb == b)),
                4,
            )
            for b in sorted({b for b, _ in infer_log})
        },
    }
    (out / f"runtime_{int(time.time())}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)
    episodes.index(out, completed)
    print(f"{sum(r['success'] for r in completed)}/{len(completed)} succeeded")


if __name__ == "__main__":
    main()
