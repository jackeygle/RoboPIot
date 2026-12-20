"""An episode is committed by publishing episode.json last. The index is derived."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

VERSION = 3


@contextmanager
def run_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".eval.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another evaluation is writing to {out}") from exc
        yield


def atomic_write(path, text):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(out, args, perturbs):
    config = dict(vars(args), perturbs=perturbs, version=VERSION)
    config.pop("perturb")
    if args.strategy in ("qwen", "hybrid"):
        config["qwen"] = os.environ.get("QWEN_SNAPSHOT") or os.environ["QWEN_MODEL"]
    if args.init_dir:
        config["initial_states"] = {
            p.name: digest(p) for p in sorted(Path(args.init_dir).glob("*.npy"))
        }
        if not config["initial_states"]:
            raise ValueError(f"No initial states under {args.init_dir}")
    path = out / "config.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != config:
            keys = sorted(
                k for k in set(saved) | set(config) if saved.get(k) != config.get(k)
            )
            raise ValueError(
                f"Run configuration differs ({keys}). Preserve the old run and choose a new --out."
            )
    elif any(out.glob("t*_s*")) or (out / "episodes.jsonl").exists():
        raise ValueError(f"Missing run config in populated directory {out}")
    else:
        atomic_write(path, json.dumps(config, indent=2) + "\n")


def read_episode(folder, *, video=None, verify_hashes=False):
    ep = json.loads((folder / "episode.json").read_text())
    if ep["name"] != folder.name or (video is not None and ep["video"] != video):
        raise ValueError("wrong identity or video setting")
    files = ["steps.jsonl"] + (["rollout.mp4"] if ep.get("video") else [])
    for name in files:
        p = folder / name
        if not p.stat().st_size:
            raise ValueError(f"empty {p}")
        if verify_hashes and digest(p) != ep["sha256"][name]:
            raise ValueError(f"bad checksum {p}")
    with (folder / "steps.jsonl").open() as stream:
        if json.loads(stream.readline())["t"] != -1:
            raise ValueError("missing initial state")
        last = None
        for i, line in enumerate(stream):
            r = json.loads(line)
            if r["t"] != i or (last and last["done"]):
                raise ValueError(f"broken step sequence {folder}")
            last = r
    if (
        not last
        or last["t"] + 1 != ep["finish_step"]
        or ep["finish_step"] > ep["max_steps"]
    ):
        raise ValueError(f"incomplete step log {folder}")
    if bool(last["done"]) != ep["success"] or (
        not ep["success"]
        and not ep.get("stopped")
        and ep["finish_step"] != ep["max_steps"]
    ):
        raise ValueError(f"termination mismatch {folder}")
    return ep


def commit(folder, summary, rows, frames):
    folder.mkdir(parents=True, exist_ok=True)
    steps = folder / "steps.jsonl"
    atomic_write(steps, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    hashes = {steps.name: digest(steps)}
    if summary["video"]:
        import imageio.v2 as imageio
        import numpy as np

        movie = folder / "rollout.mp4"
        tmp = folder / ".partial.mp4"
        with imageio.get_writer(
            tmp, fps=20, quality=7, macro_block_size=8, ffmpeg_params=["-threads", "1"]
        ) as writer:
            for a, b in frames:
                writer.append_data(np.concatenate([a, b], axis=1))
        from imageio_ffmpeg import count_frames_and_secs

        if count_frames_and_secs(tmp)[0] != summary["finish_step"] + 1:
            raise OSError(f"Invalid frame count for {tmp}")
        tmp.replace(movie)
        hashes[movie.name] = digest(movie)
    summary["sha256"] = hashes
    atomic_write(
        folder / "episode.json", json.dumps(summary, indent=1, allow_nan=False) + "\n"
    )
    return summary


def resume(out, specs, video):
    pending = []
    rows = []
    for spec in specs:
        folder = out / spec["name"]
        if not (folder / "episode.json").is_file():
            pending.append(spec)
            continue
        try:
            row = read_episode(folder, video=video, verify_hashes=True)
            if any(
                row[k] != spec[k]
                for k in (
                    "suite",
                    "task_id",
                    "trial_id",
                    "max_steps",
                    "init_dir",
                    "perturb",
                )
            ):
                raise ValueError("inconsistent episode metadata")
        except (ValueError, TypeError, OSError, KeyError) as exc:
            from uuid import uuid4

            backup = out / ".incomplete" / (folder.name + "-" + uuid4().hex)
            backup.parent.mkdir(exist_ok=True)
            folder.rename(backup)
            print(f"Preserved incomplete {folder} at {backup}: {exc}")
            pending.append(spec)
        else:
            rows.append(row)
    index(out, rows)
    return pending, rows


def index(out, rows):
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        key = f"task{r['task_id']}|{json.dumps(r.get('perturb') or {'kind': 'none'}, sort_keys=True)}"
        by[key][0] += int(r["success"])
        by[key][1] += 1
    summary = {
        k: {"success": s, "n": n, "rate": round(s / n, 3)}
        for k, (s, n) in sorted(by.items())
    }
    atomic_write(out / "episodes.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    atomic_write(out / "summary.json", json.dumps(summary, indent=1) + "\n")
