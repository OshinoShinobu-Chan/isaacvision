"""Command line interface for the IsaacVision controller (step 3)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .capabilities import (
    capability_manifest,
    summarize_capabilities,
)
from .engine import Controller, live_capability_check
from .errors import ControllerError
from .install import install_controller
from .paths import (
    DEFAULT_MODS_DIR,
    instance_mods_dir,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_install(args: argparse.Namespace) -> int:
    if args.instance:
        mods_dir = instance_mods_dir(args.instance)
    elif args.mods_dir:
        mods_dir = Path(args.mods_dir)
    else:
        mods_dir = DEFAULT_MODS_DIR
    dst = install_controller(mods_dir)
    print(f"installed controller mod -> {dst}")
    for path in sorted(dst.rglob("*")):
        if path.is_file() and "bridge" not in path.relative_to(dst).parts:
            print(f"  {path.relative_to(dst)} sha256={_sha256(path)}")
    return 0


def cmd_capabilities(args: argparse.Namespace) -> int:
    manifest = capability_manifest()
    live: Optional[Dict[str, Any]] = None
    passed = True
    if args.instance:
        controller = Controller(args.instance)
        try:
            live = live_capability_check(controller)
        except ControllerError as exc:
            print(json.dumps({"ok": False, **exc.to_dict()}, ensure_ascii=False, indent=2),
                  file=sys.stderr)
            return 1
        passed = bool(live["passed"])
    if args.json:
        if args.instance:
            _print_json({"manifest": manifest, "live": live, "passed": passed})
        else:
            _print_json(manifest)
    else:
        summary = summarize_capabilities(manifest)
        print(
            f"{summary['protocol_version']} mod={summary['mod_version']} "
            f"schema={summary['schema_target']} operations={summary['operation_count']}"
        )
        for op in summary["operations"]:
            mark = "*" if op["mutating"] else "-"
            print(f"  {mark} {op['name']}: {op['summary']}")
        if live is not None:
            print(
                f"live check: passed={passed} mod_version={live['mod_version']} "
                f"session={live['mod_session']}"
            )
    return 0 if passed else 1


def _load_plan(path: str) -> Any:
    if path == "-":
        return json.load(sys.stdin)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_execute(args: argparse.Namespace) -> int:
    if bool(args.plan) == bool(args.op):
        print("必须且只能指定 --plan 或 --op 之一", file=sys.stderr)
        return 2
    command_log = Path(args.log) if args.log else None
    controller = Controller(
        args.instance,
        command_log_path=command_log,
        response_timeout=args.timeout,
        observer_timeout=args.observer_timeout,
        max_retries=args.max_retries,
    )
    try:
        if args.plan:
            plan = _load_plan(args.plan)
            entries = controller.execute_plan(plan)
        else:
            raw_args = json.loads(args.args) if args.args else {}
            if not isinstance(raw_args, dict):
                raise ControllerError("E_INVALID_ARGS", "--args must be a JSON object")
            entries = [controller.execute(args.op, raw_args, request_id=args.request_id)]
    except json.JSONDecodeError as exc:
        print(json.dumps({"ok": False, "error_code": "E_INVALID_ARGS",
                          "message": f"invalid plan/args JSON: {exc}", "retryable": False},
                         ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    except ControllerError as exc:
        print(json.dumps({"ok": False, **exc.to_dict()}, ensure_ascii=False, indent=2),
              file=sys.stderr)
        return 1
    log_path = str(controller.command_log_path) if controller.command_log_path else None
    if args.json:
        _print_json({"ok": True, "log": log_path, "entries": entries})
    else:
        print(f"log: {log_path}")
        for entry in entries:
            validation = entry.get("validation") or {}
            print(
                f"{entry['status']} op={entry['op']} request_id={entry['request_id']} "
                f"checks={sum(1 for c in validation.get('checks', []) if c.get('passed'))}"
                f"/{len(validation.get('checks', []))}"
            )
    return 0


def cmd_validate_log(args: argparse.Namespace) -> int:
    path = Path(args.log)
    errors: List[str] = []
    if not path.exists():
        print(json.dumps({"passed": False, "errors": [f"file not found: {path}"]},
                         ensure_ascii=False, indent=2))
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("log_version", "protocol", "schema_target", "mod_version",
                "mod_session", "entries"):
        if key not in data:
            errors.append(f"missing top-level field: {key}")
    entries = data.get("entries")
    if not isinstance(entries, list):
        errors.append("entries must be an array")
        entries = []
    seen_ids = set()
    by_status: Dict[str, int] = {}
    for i, entry in enumerate(entries):
        where = f"entries[{i}]"
        if not isinstance(entry, dict):
            errors.append(f"{where} must be an object")
            continue
        for key in ("request_id", "op", "args", "attempts", "pre_snapshot",
                    "post_snapshot", "response", "validation", "status"):
            if key not in entry:
                errors.append(f"{where} missing {key}")
        rid = entry.get("request_id")
        if rid in seen_ids:
            errors.append(f"duplicate request_id: {rid}")
        seen_ids.add(rid)
        status = entry.get("status")
        by_status[status] = by_status.get(status, 0) + 1
        if status != "ok":
            errors.append(f"{where} status is {status!r}, expected 'ok'")
        validation = entry.get("validation") or {}
        if validation.get("passed") is not True:
            errors.append(f"{where} validation did not pass")
        pre_snap = entry.get("pre_snapshot")
        post_snap = entry.get("post_snapshot")
        for snap_key, snap in (("pre_snapshot", pre_snap), ("post_snapshot", post_snap)):
            if not isinstance(snap, dict):
                errors.append(f"{where}.{snap_key} must be an object")
                continue
            if snap.get("session") is None or snap.get("export_seq") is None:
                errors.append(f"{where}.{snap_key} missing session/export_seq")
        if isinstance(pre_snap, dict) and isinstance(post_snap, dict):
            if pre_snap.get("session") != post_snap.get("session"):
                errors.append(f"{where} pre/post snapshot session mismatch")
            try:
                if int(post_snap.get("export_seq")) <= int(pre_snap.get("export_seq")):
                    errors.append(f"{where} post snapshot export_seq did not advance")
            except (TypeError, ValueError):
                errors.append(f"{where} pre/post export_seq invalid")
        response = entry.get("response")
        if not isinstance(response, dict) or response.get("ok") is not True:
            errors.append(f"{where}.response is not ok")
        if response is not None and isinstance(response, dict):
            if response.get("request_id") != rid:
                errors.append(f"{where}.response request_id mismatch")
    summary = {
        "passed": not errors,
        "errors": errors,
        "entry_count": len(entries),
        "by_status": by_status,
        "mod_session": data.get("mod_session"),
        "mod_version": data.get("mod_version"),
    }
    _print_json(summary)
    return 0 if not errors else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IsaacVision controller tooling (step 3)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("install", help="安装 controller mod 到 mods 目录")
    p.add_argument("--instance", help="安装到 runs/instances/<instance>/game/mods")
    p.add_argument("--mods-dir", help="直接指定 mods 目录（默认 runs/game/mods）")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("capabilities", help="输出能力清单；可选的 --instance 与运行中 mod 核对")
    p.add_argument("--instance", help="连接实例读取 ready 中的实时能力列表并比较")
    p.add_argument("--json", action="store_true", help="输出完整 JSON")
    p.set_defaults(func=cmd_capabilities)

    p = sub.add_parser("execute", help="执行单个操作或操作计划并做 observer 交叉校验")
    p.add_argument("--instance", required=True, help="运行中的实例名")
    p.add_argument("--plan", help="计划 JSON 文件路径（列表或 {\"ops\": [...]}），'-' 表示 stdin")
    p.add_argument("--op", help="单个白名单操作名")
    p.add_argument("--args", help="单个操作的 JSON 参数对象字符串")
    p.add_argument("--request-id", help="可选 request_id（仅 --op 使用）")
    p.add_argument("--log", help="命令日志输出路径（默认 runs/dataset/controller/<instance>_command_log.json）")
    p.add_argument("--timeout", type=float, help="等待 mod 响应超时秒数")
    p.add_argument("--observer-timeout", type=float, help="等待 observer 快照超时秒数")
    p.add_argument("--max-retries", type=int, help="传输超时自动重试次数（沿用 request_id）")
    p.add_argument("--json", action="store_true", help="输出完整 entries JSON")
    p.set_defaults(func=cmd_execute)

    p = sub.add_parser("validate-log", help="校验命令日志中所有操作均成功且 observer 交叉校验通过")
    p.add_argument("log")
    p.set_defaults(func=cmd_validate_log)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)
