"""Paired comparison of recovery strategies run on the same episodes (same task, init state, perturbation).

  python -m robopilot.analysis.compare_strategies results/last_r1/recdev_monitor results/last_r1/recdev_fixed_home ...
The first run is the reference (normally --strategy monitor: same policy, no intervention).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from robopilot.episodes import read_episode
from robopilot.eval_vla import parse_range
from robopilot.recovery.policy import is_motion


def load(run: Path) -> dict:
    rows = {}
    config_path = run / "config.json"
    cfg = json.loads(config_path.read_text()) if config_path.exists() else {}
    for line in (run / "episodes.jsonl").read_text().splitlines():
        r = json.loads(line)
        name = r["name"]
        if name in rows:
            raise ValueError(f"Duplicate episode {run}/{name}")
        if (
            cfg
            and read_episode(run / name, verify_hashes=cfg.get("version", 0) >= 3) != r
        ):
            raise ValueError(f"Stale index {run}/{name}")
        rows[name] = r
    if not rows:
        raise ValueError(f"Empty run {run}")
    if cfg:
        expected = (
            len(parse_range(cfg["tasks"]))
            * len(parse_range(cfg["trials"]))
            * len(cfg["perturbs"])
        )
        if len(rows) != expected:
            raise ValueError(f"Incomplete run {run}: {len(rows)}/{expected}")
    return rows


def validate(runs, data):
    if len(runs) < 2:
        raise ValueError("Provide at least two runs")
    configs = [
        json.loads((r / "config.json").read_text())
        if (r / "config.json").exists()
        else {}
        for r in runs
    ]
    ref = data[0]
    for run, cfg, rows in zip(runs, configs, data):
        for key in ("version", "initial_states", "max_recoveries"):
            if cfg.get(key) != configs[0].get(key):
                raise ValueError(f"Different {key} in {run}")
        if rows.keys() != ref.keys():
            raise ValueError(
                f"Unpaired episodes in {run}: {sorted(rows.keys() ^ ref.keys())[:5]}"
            )
        for name, row in rows.items():
            for key in (
                "suite",
                "task_id",
                "trial_id",
                "instruction",
                "perturb",
                "max_steps",
                "init_dir",
                "checkpoint",
                "dtype",
            ):
                if row.get(key) != ref[name].get(key):
                    raise ValueError(f"Different {key} in {run}/{name}")


def kind(r):
    return (r.get("perturb") or {"kind": "none"})["kind"]


def trigger(row):
    return next((e["t"] for e in row["events"] if e["type"] == "perturb_start"), None)


def first_difference(run, ref_run, row, reference):
    """Compare executed commands up to the earliest supervisor decision."""

    def cutoff(r):
        return min(
            (e["t"] for e in r["events"] if e["type"] == "recovery"),
            default=r["finish_step"],
        )

    limit = min(cutoff(row), cutoff(reference))
    with (
        (run / row["name"] / "steps.jsonl").open() as a,
        (ref_run / reference["name"] / "steps.jsonl").open() as b,
    ):
        next(a)
        next(b)
        for t in range(limit):
            if json.loads(next(a))["action"] != json.loads(next(b))["action"]:
                return t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--md")
    ap.add_argument(
        "--strict-pairs",
        action="store_true",
        help="Require identical commands before intervention and matched perturbation triggers",
    )
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    data = [load(r) for r in runs]
    validate(runs, data)
    ref = data[0]
    differences = []
    lines = [
        "| 策略 | 扰动 | 实际触发扰动 | 触发时刻不同 | 决策前动作不同 | 成功 | 挽回（参照失败→成功） | 破坏（参照成功→失败） | 介入的轨迹 | 介入次数 | 介入后成功 | Qwen 直接执行 | 解析失败 / 重复替换 | Qwen 中位延迟 s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for run, d in zip(runs, data, strict=True):
        names = sorted(d)
        by = defaultdict(list)
        for n in names:
            by[kind(d[n])].append(n)
        for k, ns in sorted(by.items()):
            triggered = sum(trigger(d[n]) is not None for n in ns)
            different = sum(trigger(d[n]) != trigger(ref[n]) for n in ns)
            pre_diff = 0
            if run != runs[0]:
                for n in ns:
                    t = first_difference(run, runs[0], d[n], ref[n])
                    pre_diff += int(t is not None)
                    if t is not None or trigger(d[n]) != trigger(ref[n]):
                        differences.append(
                            f"{run.name}/{n} (first action change={t}, trigger={trigger(d[n])}, reference trigger={trigger(ref[n])})"
                        )
            succ = sum(d[n]["success"] for n in ns)
            rescued = sum(d[n]["success"] and not ref[n]["success"] for n in ns)
            broken = sum(ref[n]["success"] and not d[n]["success"] for n in ns)
            events = [
                e for n in ns for e in d[n]["events"] if e.get("type") == "recovery"
            ]
            intervened = [n for n in ns if any(is_motion(e) for e in d[n]["events"])]
            n_int = sum(map(is_motion, events))
            ok_after = sum(d[n]["success"] for n in intervened)
            q = [e for e in events if e.get("chooser") == "qwen"]
            choices = Counter(
                e["name"]
                for e in q
                if is_motion(e) and e.get("parsed") and not e.get("override")
            )
            invalid = sum(e.get("parsed") is False for e in q)
            overrides = sum(bool(e.get("override")) for e in q)
            lat = [e["qwen_seconds"] for e in q if "qwen_seconds" in e]
            after = f"{ok_after}/{len(intervened)}" if intervened else "—"
            lines.append(
                f"| {run.name} | {k} | {triggered}/{len(ns)} | {different} | {pre_diff} | {succ}/{len(ns)} | {rescued} | {broken} | {len(intervened)} | {n_int} | "
                f"{after} | {dict(choices) if choices else '—'} | "
                f"{invalid} / {overrides} | {round(median(lat), 3) if lat else '—'} |"
            )
    t = "\n".join(lines)
    if differences:
        t += "\n\n### 配对差异（从第 0 步开始计数）\n\n" + "\n".join(
            f"- {d}" for d in differences
        )
    print(t)
    if a.md:
        Path(a.md).write_text(t + "\n")
    if a.strict_pairs and differences:
        raise SystemExit("Unequal pre-intervention commands or trigger times")


if __name__ == "__main__":
    main()
