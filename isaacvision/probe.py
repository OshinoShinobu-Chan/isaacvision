"""Real-game acceptance probes. All outputs are local, diagnostic only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import select
from time import monotonic_ns

from .actions import CANDIDATES, KEYS, describe
from .launch import CORE, GAME_SHA, ROOT, open_game
from .protocol import game_seed
from .replay import Recorder


SMOKE = [0, 8, 8, 24, 24, 24, 0, 2, 2, 0]
SWITCH = [8, 2, 0, 16, 64, 0] + [24] * 14 + [34] * 14 + [0] * 4


def version():
    """Identify the exact uncommitted bridge, environment and binary dependencies."""
    files = ["mod/main.lua", "uv.lock", "isaacvision/actions.py", "isaacvision/env.py",
             "isaacvision/launch.py", "isaacvision/protocol.py", "isaacvision/x11.py"]
    return {str(p): hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in [*files, CORE.relative_to(ROOT)]}


def _episode(env, seed, script, *, pause=False):
    _, start = env.reset(seed=seed)
    before = start["state"]
    rows = []
    if pause:
        # An unsolicited packet while idle is incompatible with lockstep.
        if select.select([env._conn], [], [], 0.5)[0]:
            raise ValueError("unsolicited game data during idle check")
    for action in script:
        _, _, ended, truncated, info = env.step(action)
        rows.append(info)
        if ended or truncated:
            break
    return {"start": before, "ready_ns": start["ready_ns"], "rows": rows}


def _start_signature(state):
    return tuple(state[k] for k in ("seed", "stage", "room", "character", "x", "y", "vx", "vy",
                                    "red_hearts", "soul_hearts", "tick", "fire_direction"))


def _effects(ep):
    return [(r["received"], *[r["state"][k] for k in ("x", "y", "vx", "vy", "fire_direction")])
            for r in ep["rows"] if r["valid"]]


def _summary(episodes):
    rows = [r for ep in episodes for r in ep["rows"]]
    paired = sum(r["paired"] for r in rows)
    valid = sum(r["valid"] for r in rows)
    runs = [ep["start"]["run"] for ep in episodes]
    same_start = (len(runs) >= 2 and len(set(runs)) == len(runs)
                  and len({_start_signature(ep["start"]) for ep in episodes}) == 1)
    return {
        "attempts": len(rows), "paired": paired, "valid": valid,
        "pairing_rate": paired / len(rows) if rows else 0,
        "dropped": sum(r.get("dropped", 0) for r in rows),
        "identical_pixels": sum(r.get("identical_pixels", False) for r in rows),
        "sample_ns": sum(ep["rows"][-1].get("ready_ns", ep["ready_ns"]) - ep["ready_ns"]
                         for ep in episodes),
        "same_start": same_start,
        "faults": [r.get("reason") for r in rows if not r["valid"]],
    }


def _execute(args, control, scripts):
    meta = dict(authorized=True, training_eligible=False, control=control, game_sha256=GAME_SHA,
                platform="Linux/Wine", seed=args.seed, bindings=list(KEYS), script=args.task,
                size=[854, 480], frame_repeat=1, sources=version(), clock="monotonic_ns",
                game="v1.7.9b.J835", lp_num_threads=int(os.environ.get("LP_NUM_THREADS", "6")))
    recorder = (Recorder(args.output / f"trace-{control}", meta, max_bytes=args.limit_mib << 20)
                if args.record else nullcontext())
    episodes = []
    with recorder as trace:
        with open_game(wine=args.wine, control=control, probe=True, recorder=trace,
                       startup_timeout=args.startup_timeout) as env:
            for i, script in enumerate(scripts):
                episode = _episode(env, args.seed, script, pause=args.task == "smoke" and i == 0)
                episodes.append(episode)
                if episode["rows"][-1].get("truncated"):
                    break
            if args.task == "smoke":
                env.takeover()
    summary = _summary(episodes)
    print(control, json.dumps(summary, ensure_ascii=False)[:500], flush=True)
    return {"summary": summary, "episodes": episodes, "metadata": meta}


def _timing(seed, count):
    # Interleave fixed reversals and balanced random bursts. This workload
    # exercises short holds without requiring room navigation in M0.
    rng = random.Random(seed)
    script = []
    while len(script) < count:
        script.extend(SMOKE)
        script.extend([2, 2, 2, 0])
        for _ in range(24):
            mask = rng.choice(CANDIDATES)
            reverse = (mask & 240) | (mask & 3) << 2 | (mask & 12) >> 2
            length = rng.randint(1, 3)
            script.extend([mask] * length + [reverse] * length)
    return script[:count]


def _passed(result, scripts):
    summary = result["summary"]
    return (summary["same_start"] and summary["pairing_rate"] >= 0.99
            and summary["valid"] == summary["paired"] and len(result["episodes"]) == len(scripts)
            and all([r["selected"] for r in ep["rows"]] == script and
                    not any(r.get("truncated") or r.get("terminated") for r in ep["rows"])
                    for ep, script in zip(result["episodes"], scripts, strict=True)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("smoke", "compare", "timing"))
    parser.add_argument("--wine", default="wine")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--startup-timeout", type=float, default=150)
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--record", action="store_true", help="retain diagnostic game RGB locally")
    parser.add_argument("--limit-mib", type=int, default=512)
    parser.add_argument("--authorize-local", action="store_true", required=True,
                        help="authorize isolated single-player script and diagnostic records only")
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 60000 or not 1 <= args.limit_mib <= 32768:
        parser.error("steps or byte limit out of range")
    game_seed(args.seed)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {"task": args.task, "seed": args.seed, "game_sha256": GAME_SHA,
              "training_eligible": False, "started_ns": monotonic_ns(), "passed": False}
    try:
        scripts = [SMOKE, SMOKE]
        if args.task == "timing":
            scripts.append(_timing(args.seed, args.steps))
        if args.task == "compare":
            scripts = [[0, mask, mask, mask, 0, 0] for mask in CANDIDATES] + [SWITCH]
            with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
                jobs = {key: pool.submit(_execute, args, key, scripts) for key in ("mod", "keyboard")}
                for key, job in jobs.items():
                    report[key] = job.result()
            report["actions"] = compare(report["mod"]["episodes"], report["keyboard"]["episodes"])
            report["passed"] = (all(_passed(report[k], scripts) for k in ("mod", "keyboard"))
                                and all(row["enabled"] for row in report["actions"])
                                and _effects(report["mod"]["episodes"][-1]) ==
                                _effects(report["keyboard"]["episodes"][-1]))
        else:
            report["mod"] = _execute(args, "mod", scripts)
            episodes = report["mod"]["episodes"]
            report["passed"] = (_passed(report["mod"], scripts) and
                                _effects(episodes[0]) == _effects(episodes[1]))
    except (OSError, RuntimeError, ValueError) as exc:
        report.update(passed=False, error=str(exc))
        raise
    finally:
        report["finished_ns"] = monotonic_ns()
        temporary = args.output / "report.partial"
        with temporary.open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, allow_nan=False)
        temporary.rename(args.output / "report.json")
    return 0 if report["passed"] else 1


def compare(mod, keyboard):
    """Require matching starts, game-side button queries and observed outcomes."""
    table = []
    for index, mask in enumerate(CANDIDATES):
        item = {**describe(mask), "enabled": False, "reason": "untested"}
        table.append(item)
        if index >= min(len(mod), len(keyboard)):
            continue
        a, b = mod[index], keyboard[index]
        if _start_signature(a["start"]) != _start_signature(b["start"]):
            item["reason"] = "start"
            continue
        expected = [0, mask, mask, mask, 0, 0]
        if any([r.get("received") for r in e["rows"] if r["valid"]] != expected for e in (a, b)):
            item["reason"] = "receipt"
        elif _effects(a) != _effects(b):
            item["reason"] = "outcome"
        else:
            item.update(enabled=True, reason="matched")
    return table


if __name__ == "__main__":
    raise SystemExit(main())
