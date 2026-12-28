"""Command line for local controlled capture."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import zstandard

from isaacvision.dataset.source import verify_source

from .capture.dashboard import serve
from .capture.runner import collect, compare, room_report, verify_run
from .io import atomic, canonical
from .planning.recipe import (
    BALANCED_PROFILES,
    DEFAULT_OUTPUT,
    DEFAULT_WINE,
    MAX_BYTES,
    ROOT,
    environment,
    plan,
)
from .planning.rooms import catalog
from .review.audit import audit_run


def _parser():
    cli = argparse.ArgumentParser(description="IsaacVision 受控采集与单帧重放")
    sub = cli.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("preflight", "检查游戏、Wine、依赖和软件渲染"),
        ("catalog", "清点整个非贪婪模板目录"),
        ("plan", "生成锁定配方"),
        ("capture", "执行或续跑配方；自动启动本机网页"),
        ("verify", "校验本机作业及其所有原始包"),
        ("room-report", "只读汇总锁定配方在当前作业中的房间模板进度"),
        ("audit", "对封存作业独立重放两次并逐组消融，生成归属报告"),
        ("display-dictionary", "从分离双底座或三底座封存帧重建各位置的收藏品输入与碰撞表"),
        ("compare", "比对两次独立采集的场景及像素摘要"),
        ("source", "校验两端共用的 iv-source/1 原始包"),
        ("dashboard", "单独启动只读网页，查看正在运行或已结束的任务"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        if name in ("preflight", "catalog", "plan", "capture", "verify", "audit", "display-dictionary"):
            cmd.add_argument("--game", type=Path, default=ROOT / "runs/game")
        if name in ("preflight", "plan", "capture", "audit", "display-dictionary"):
            cmd.add_argument("--wine", type=Path, default=Path(os.environ.get("IV_WINE", DEFAULT_WINE)))
            cmd.add_argument("--gl-include", type=Path)
        if name in ("catalog", "plan"):
            cmd.add_argument("--cap", type=int, choices=[2, 4, 8], default=4)
            cmd.add_argument("--seed", type=int, default=1234567)
        if name in ("capture", "dashboard"):
            cmd.add_argument("--port", type=int, default=8765)
            cmd.add_argument("--refresh", type=int, default=60, help="自动刷新间隔，单位秒")
        if name in ("plan", "capture", "verify", "compare", "audit", "room-report", "display-dictionary"):
            cmd.add_argument("recipe", type=Path)
        if name == "catalog":
            cmd.add_argument("--diverse", action="store_true")
            cmd.add_argument("--save", type=Path)
        if name == "plan":
            cmd.add_argument("--profile", choices=["probe", "load-probe", "impact-check", "rooms", "targeted", "mapped",
                                                   *BALANCED_PROFILES, "custom", "window"],
                             default="probe")
            cmd.add_argument("--scenes", type=Path)
            cmd.add_argument("--limit", type=int)
        if name == "capture":
            cmd.add_argument("--output", type=Path, default=Path(os.environ.get("IV_OUTPUT", DEFAULT_OUTPUT)))
            cmd.add_argument("--name", required=True, help="独立任务子目录名")
            cmd.add_argument("--workers", type=int, default=1)
            cmd.add_argument("--threads", type=int, default=2, help="每副本 llvmpipe 线程数")
            cmd.add_argument("--budget-bytes", type=int, default=MAX_BYTES)
            cmd.add_argument("--scratch", type=Path)
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument("--max-new", type=int, help="本次最多分配多少个新场景")
            cmd.add_argument("--no-dashboard", action="store_true")
        if name in ("dashboard", "verify", "compare", "source", "audit", "room-report", "display-dictionary"):
            cmd.add_argument("run", type=Path)
        if name in ("audit", "room-report", "display-dictionary"):
            cmd.add_argument("--report", type=Path, required=True,
                             help="新建报告文件（.json.zst 启用流式压缩）" if name == "audit" else "新建报告文件")
        if name == "display-dictionary":
            cmd.add_argument("--number", type=int, required=True, help="配方中分离双底座或三底座的位置编号，从 0 开始")
        if name == "audit":
            cmd.add_argument("--workers", type=int, default=1, help="并行重放的父帧数（1–8）")
            cmd.add_argument("--icons", action="store_true", help="报告可隔离的底座、饰品、HUD 图标和骰子地面图样的逐候选替换结果")
            cmd.add_argument("--tasks", action="store_true", help="对当前环境的作业独立重放两次，逐任务核对标注和输入")
        if name == "compare":
            cmd.add_argument("other", type=Path)
        if name == "verify":
            cmd.add_argument("--replay", action="store_true")
    return cli


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    code = 0
    try:
        if a.command == "dashboard":
            serve(a.run, port=a.port, refresh=a.refresh)
            return 0
        if a.command == "preflight":
            result = environment(a.game, a.wine, include=a.gl_include)
        elif a.command == "catalog":
            full = catalog(a.game, cap=a.cap, diverse=a.diverse, seed=a.seed)
            if a.save:
                atomic(a.save, canonical(full))
            result = {k: v for k, v in full["stats"].items() if type(v) is int}
            result["fingerprint"] = full["fingerprint"]
        elif a.command == "plan":
            result = plan(a.recipe, a.game, a.wine, profile=a.profile, seed=a.seed, cap=a.cap,
                          limit=a.limit, custom=a.scenes, include=a.gl_include)
        elif a.command == "capture":
            status = collect(a.recipe, a.output, a.name, a.game, a.wine, workers=a.workers,
                             threads=a.threads, budget_bytes=a.budget_bytes, scratch=a.scratch,
                             include=a.gl_include, max_new=a.max_new, resume=a.resume,
                             port=None if a.no_dashboard else a.port, refresh=a.refresh)
            result = {k: v for k, v in status.items() if k not in ("workers", "recent")}
            code = 0 if status["state"] == "completed" else 3
        elif a.command == "verify":
            result = verify_run(a.run, a.recipe, replay_game=a.game if a.replay else None)
            code = 3 if result["missing"] else 0
        elif a.command == "room-report":
            result = room_report(a.recipe, a.run, a.report)
        elif a.command == "audit":
            result = audit_run(a.recipe, a.run, a.game, a.wine, a.report,
                               substitutions=a.icons, tasks=a.tasks, include=a.gl_include, workers=a.workers)
        elif a.command == "display-dictionary":
            from .review.display_dictionary import build_dictionary

            result = build_dictionary(a.recipe, a.run, a.game, a.wine, a.report,
                                      number=a.number, include=a.gl_include)
        elif a.command == "compare":
            result = compare(a.run, a.other, a.recipe)
            code = 3 if result["scene_mismatches"] else 0
        else:
            result = verify_source(a.run)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError,
            zstandard.ZstdError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    sys.exit(main())
