"""Command line interface for observer mod tooling."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import List, Optional

from .align import align_snapshot
from .install import install_observer
from .paths import ROOT
from .replay import replay_records
from .transport import collect_log, resolve_log_path
from .validation import load_snapshot_files, validate_snapshot


def cmd_install(args: argparse.Namespace) -> int:
    if args.instance:
        mods_dir = ROOT / "runs" / "instances" / args.instance / "game" / "mods"
    elif args.mods_dir:
        mods_dir = Path(args.mods_dir)
    else:
        mods_dir = ROOT / "runs" / "game" / "mods"
    dst = install_observer(mods_dir)
    print(f"installed observer mod -> {dst}")
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(dst)} sha256={hashlib.sha256(p.read_bytes()).hexdigest()}")
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    log_path = resolve_log_path(args.instance, args.log)
    records = collect_log(
        log_path,
        Path(args.out),
        timeout=args.timeout,
        min_snapshots=args.min_snapshots,
        from_end=args.from_end,
        write_progress=not args.quiet,
    )
    print(f"collected {len(records)} snapshot(s) from {log_path} -> {args.out}")
    return 0 if records else 1


def cmd_validate(args: argparse.Namespace) -> int:
    records = load_snapshot_files([Path(p) for p in args.paths])
    all_errors = {}
    for r in records:
        errs = validate_snapshot(r)
        if errs:
            all_errors[r.get("_path", "?")] = errs
    print(json.dumps({
        "snapshot_count": len(records),
        "valid": len(records) - len(all_errors),
        "invalid": len(all_errors),
        "errors": all_errors,
    }, ensure_ascii=False, indent=2))
    return 0 if records and not all_errors else 1


def cmd_replay(args: argparse.Namespace) -> int:
    records = load_snapshot_files([Path(p) for p in args.paths])
    report = replay_records(records)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"snapshots: {report['snapshot_count']}  errors: {len(report['errors'])}")
        for err in report["errors"]:
            print(f"  ERROR: {err}")
        for s in report["snapshots"]:
            counts = ", ".join(f"{k}={v}" for k, v in sorted(s["entity_counts"].items()))
            print(
                f"session={s['session']} seq={s['seq']:04d} frame={s['frame']:6d} "
                f"reason={s['reason']} room={s['room_index']} shape={s['room_shape']} "
                f"doors={s['doors']} grids={s['grid_entities']} "
                f"players={s['players']} entities[{counts}]"
            )
    return 0 if not report["errors"] else 1


def cmd_align(args: argparse.Namespace) -> int:
    records = load_snapshot_files([Path(p) for p in args.snapshots])
    result = align_snapshot(
        records,
        frame=args.frame,
        time_ms=args.time_ms,
        session=args.session,
        screenshot=Path(args.screenshot) if args.screenshot else None,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IsaacVision observer mod tooling")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("install", help="安装 observer mod 到 mods 目录")
    p.add_argument("--instance", help="安装到 runs/instances/<instance>/game/mods")
    p.add_argument("--mods-dir", help="直接指定 mods 目录（默认 runs/game/mods）")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("collect", help="从游戏 log.txt 收集并重组 observer JSON")
    p.add_argument("--log", help="游戏 log.txt 路径")
    p.add_argument("--instance", help="实例名（自动解析该实例的 log.txt）")
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--min-snapshots", type=int, default=1)
    p.add_argument("--from-end", action="store_true", help="只读取命令启动后新产生的日志")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_collect)

    p = sub.add_parser("validate", help="校验 observer snapshot JSON 结构与完整性")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("replay", help="回放/检查 observer snapshot 时间线")
    p.add_argument("paths", nargs="+")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("align", help="按帧号/时间将截图与 observer snapshot 对齐")
    p.add_argument("--snapshots", nargs="+", required=True)
    p.add_argument("--frame", type=int)
    p.add_argument("--time-ms", type=float)
    p.add_argument("--session", type=int)
    p.add_argument("--screenshot")
    p.add_argument("--out")
    p.set_defaults(func=cmd_align)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)
