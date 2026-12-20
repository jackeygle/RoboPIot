"""Per-episode metrics from steps.jsonl / episode.json (uses privileged object poses: evaluation only).

  python -m robopilot.analysis.episode_metrics results/last_r1/<run> [--md out.md]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

LIFT_M = 0.03     # target counts as lifted when 3 cm above its settled start height
TABLE_M = 0.01    # ... and as back on the table when within 1 cm of it


def episode_metrics(ep_dir: Path) -> dict:
    ep = json.loads((ep_dir / "episode.json").read_text())
    rows = [json.loads(l) for l in open(ep_dir / "steps.jsonl")]
    target = ep["target"]
    z0 = rows[0]["objects"][target][2]
    steps = rows[1:]
    starts = [e for e in ep["events"] if e["type"] == "perturb_start"]
    t_p = starts[0]["t"] if starts else None

    closes, lifted, drops, relifts = [], False, 0, 0
    prev_g = -1.0
    lifted_before = False
    for r in steps:
        g = r["action"][-1]
        if prev_g < 0 < g:
            closes.append(r["t"])
        prev_g = g
        z = r["objects"][target][2]
        if not lifted and z > z0 + LIFT_M:
            lifted = True
            if lifted_before:
                relifts += 1
            lifted_before = True
        elif lifted and z < z0 + TABLE_M:
            lifted = False
            drops += 1
    gq = [r["gripper_qpos"][0] - r["gripper_qpos"][1] for r in steps]
    push_cm = None
    ends = [e["t"] for e in ep["events"] if e["type"] == "perturb_end"]
    if starts and ends and starts[0].get("kind") == "grasp_offset" and steps:
        a = steps[max(t_p - 1, 0)]["eef_pos"]
        b = steps[min(ends[0] + 3, len(steps) - 1)]["eef_pos"]
        push_cm = round(100 * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5, 1)
    tz = steps[-1]["objects"][target][2] - z0 if steps else 0.0
    m = {
        "name": ep["name"], "task_id": ep["task_id"], "trial_id": ep["trial_id"],
        "perturb": ep.get("perturb"), "success": ep["success"], "finish_step": ep["finish_step"],
        "triggered": t_p is not None, "t_perturb": t_p,
        "grasp_attempts": len(closes),
        # grasp_offset holds the gripper open, so the interrupted close lands once more right after it
        "attempts_after_perturb": max(0, sum(1 for t in closes if t_p is not None and t > t_p)
                                      - (1 if (ep.get("perturb") or {}).get("kind") == "grasp_offset" else 0)),
        "ever_lifted": lifted_before, "drops": drops, "relifts": relifts,
        "min_finger_gap": round(min(gq), 4) if gq else None,
        "actual_push_cm": push_cm, "target_toppled": tz < -0.02,
        "policy_seconds_share": ep.get("policy_seconds_share"), "sim_wall_seconds": ep.get("sim_wall_seconds"),
    }
    if not ep["success"]:
        m["failure"] = ("never_lifted" if not lifted_before else
                        "dropped" if drops and not lifted else "lifted_not_placed")
    return m


def load_run(run: Path) -> list[dict]:
    return [episode_metrics(d) for d in sorted(run.iterdir()) if (d / "episode.json").exists()]


def _median(xs):
    xs = sorted(xs)
    return "—" if not xs else xs[len(xs) // 2]


def table(ms: list[dict]) -> str:
    by = defaultdict(list)
    for m in ms:
        p = m["perturb"] or {"kind": "none"}
        by[json.dumps(p, sort_keys=True)].append(m)
    lines = ["| 扰动 | 次数 | 触发 | 成功 | 触发后失败 | 触发后模型自行再抓 | 再抓后成功 | 掉落 | 物体倒下 | 实际推移 cm（中位） | 失败类型 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k, g in by.items():
        trig = [m for m in g if m["triggered"]]
        fail_t = [m for m in trig if not m["success"]]
        retry = [m for m in trig if m["attempts_after_perturb"] > 0 or m["relifts"] > 0]
        retry_ok = [m for m in retry if m["success"]]
        kinds = defaultdict(int)
        for m in g:
            if not m["success"]:
                kinds[m["failure"]] += 1
        p = json.loads(k)
        label = p.pop("kind") + (" " + ", ".join(f"{a}={b}" for a, b in p.items()) if p else "")
        lines.append(f"| {label} | {len(g)} | {len(trig)} | {sum(m['success'] for m in g)} | {len(fail_t)} | "
                     f"{len(retry)} | {len(retry_ok)} | {sum(m['drops'] > 0 for m in g)} | {sum(m['target_toppled'] for m in g)} | "
                     f"{_median([m['actual_push_cm'] for m in g if m['actual_push_cm'] is not None])} | "
                     f"{', '.join(f'{a} {b}' for a, b in sorted(kinds.items())) or '—'} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--md")
    ap.add_argument("--jsonl")
    a = ap.parse_args()
    ms = [m for r in a.runs for m in load_run(Path(r))]
    t = table(ms)
    print(t)
    if a.md:
        Path(a.md).write_text(t + "\n")
    if a.jsonl:
        with open(a.jsonl, "w") as f:
            for m in ms:
                f.write(json.dumps(m) + "\n")


if __name__ == "__main__":
    main()
