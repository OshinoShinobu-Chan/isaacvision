"""Compare Mod input with foreground keyboard input in two isolated games."""

import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from subprocess import SubprocessError
from tempfile import NamedTemporaryFile
from time import monotonic_ns

from ..bridge.actions import KEYS
from ..bridge.protocol import game_seed
from ..config import Config, load_config
from ..env.launch import GAME_SHA, open_comparison
from .verify import (
    ITEM_SCRIPTS,
    MAX_REPORT_BYTES,
    SCRIPTS,
    check_comparison,
    render_settings,
    source_hashes,
)


def _run(config: Config, control, seed, authorized):
    metadata = dict(
        authorized=authorized,
        training_eligible=False,
        control=control,
        seed=seed,
        game="v1.7.9b.J835",
        game_sha256=GAME_SHA,
        platform="Linux/Wine",
        bindings=list(KEYS),
        frame_repeat=1,
        clock="monotonic_ns",
        sources=source_hashes(config),
        **render_settings(config),
    )
    episodes = []
    with open_comparison(config=config, control=control, authorized=authorized) as env:
        for index, script in enumerate(SCRIPTS, 1):
            options = {"comparison_items": True} if script in ITEM_SCRIPTS else None
            _, start = env.reset(seed=seed, options=options)
            rows = []
            for mask in script:
                _, _, terminated, truncated, info = env.step(mask)
                if terminated or truncated or not info["valid"]:
                    raise ValueError(
                        f"{control} episode {index} step {len(rows) + 1} mask {mask}: "
                        f"{info.get('reason', 'invalid step')}"
                    )
                rows.append(info)
            episodes.append(
                dict(
                    start=start["state"],
                    ready_ns=start["ready_ns"],
                    segment=start["segment"],
                    rows=rows,
                )
            )
        return dict(
            instance=env.instance, isolation=env.isolation, metadata=metadata, episodes=episodes
        )


def _publish(path, report):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))
        stream.flush()
        if os.fstat(stream.fileno()).st_size > MAX_REPORT_BYTES:
            raise ValueError("comparison exceeds 4 MiB")
        os.link(stream.name, path)  # Never replace an existing report or symlink.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, help="TOML overrides instead of isaacvision.local.toml"
    )
    parser.add_argument("--wine", help="Override paths.wine")
    parser.add_argument("--seed", type=int, help="Override runtime.comparison_seed")
    parser.add_argument(
        "--output", type=Path, help="New local JSON report (overrides paths.action_report)"
    )
    parser.add_argument(
        "--authorize-local",
        action="store_true",
        required=True,
        help="Authorize local single-player input and diagnostic records",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.wine is not None:
            config = replace(config, paths=replace(config.paths, wine=args.wine))
        seed = args.seed if args.seed is not None else config.runtime.comparison_seed
        output = args.output if args.output is not None else config.paths.action_report
        game_seed(seed)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"refusing to overwrite {output}")
        if output.resolve().is_relative_to(config.paths.game_dir.resolve()):
            raise ValueError("action report must be outside the game installation")
        report = dict(
            task="compare",
            seed=seed,
            game_sha256=GAME_SHA,
            training_eligible=False,
            started_ns=monotonic_ns(),
        )
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
            jobs = {
                key: pool.submit(_run, config, key, seed, args.authorize_local)
                for key in ("mod", "keyboard")
            }
            for key, job in jobs.items():
                report[key] = job.result()
        report["finished_ns"] = monotonic_ns()
        report["actions"] = check_comparison(report, config)
        report["passed"] = True
        _publish(output, report)
    except (OSError, RuntimeError, ValueError, SubprocessError) as exc:
        print(f"comparison failed: {exc}", file=sys.stderr)
        return 1
    print(f"{len(report['actions'])} verified actions: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
