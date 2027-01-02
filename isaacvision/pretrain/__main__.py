"""Command line entry point for the versioned recipe and local live tools."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from time import monotonic

from isaacvision.config import load_config
from isaacvision.config.paths import checked_path

from .pipeline.preflight import preflight
from .runtime.artifacts import new_directory, publish
from .scenario.recipe import Profile, load_recipe
from .scenario.schedule import first_pairs, load_sources


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="IsaacVision 预训练与配方检查")
    parser.add_argument("--config", type=Path, help="本地 TOML 覆盖文件")
    parser.add_argument("--action-report", type=Path, help="指定动作对照报告")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="只做离线配方、候选、评分与配额检查")
    inspect.add_argument("--profile", choices=("smoke", "full"))
    rebuild = commands.add_parser("rebuild", help="两实例复核开发起点，默认每组前两对")
    rebuild.add_argument("--trial", help="只复现清单中指定的开发任务标识")
    compare = commands.add_parser("compare", help="单独运行一轮开发来源的教师比较或复核")
    compare.add_argument("stage", choices=("selection", "confirmation", "handoff", "audit"))
    compare.add_argument("--directory", type=Path, help="首轮返回的目录，后续各轮必填")
    for command in (rebuild, compare):
        command.add_argument(
            "--retain-frames", action="store_true", help="仅在本次开发采集中保留原生 PNG 供复核"
        )
    rescore = commands.add_parser(
        "rescore",
        help="开发者诊断：离线复算一段评分并显示差异",
        description=(
            "只读复算本地回执，不启动游戏。评分一致时输出评分；"
            "不一致时向标准错误输出 JSON 差异报告，退出码为 1。"
        ),
    )
    rescore.add_argument("trace", type=Path, help="完整的单段评分证据")
    rescore.add_argument("--sha256", help="与独立清单中的摘要核对")
    check = commands.add_parser("check", help="复审交接表，创建有限运行并验证合成更新与恢复")
    check.add_argument("--teachers", type=Path, required=True, help="已完成三轮比较的教师目录")
    screen = commands.add_parser("screen", help="在新来源上复核合格教师")
    train = commands.add_parser("train", help="运行有限训练，可在首批后暂停并从检查点恢复")
    flags = train.add_mutually_exclusive_group()
    flags.add_argument("--pause", action="store_true", help="完成第一批和两次更新后停止")
    flags.add_argument("--resume", action="store_true", help="从已核验的暂停点继续")
    evaluate = commands.add_parser("evaluate", help="按同一批新起点配对检查初始与短训快照")
    for command in (screen, train, evaluate):
        command.add_argument("--run", type=Path, required=True, help="check 输出的私有运行目录")
    for command in (inspect, rebuild, rescore, compare, check):
        command.add_argument("--sources", type=Path, help="复核冻结的来源清单")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    cfg = load_config(args.config, action_report=args.action_report)
    settings = cfg.pretrain
    recipe = load_recipe(settings.recipe, game_dir=cfg.paths.game_dir)
    supplied = getattr(args, "sources", None)
    profile: Profile = getattr(args, "profile", None) or settings.mode
    if args.command != "inspect" and profile != "smoke":
        raise ValueError("full mode supports offline inspection only")
    report = preflight(recipe, profile)
    if args.command in ("check", "screen", "train", "evaluate"):
        from .pipeline.runner import launch
        from .runtime.registration import register

        stage = args.command
        if stage == "check":
            root = register(cfg, recipe, supplied, args.teachers)
        else:
            root = args.run.absolute()
        if stage == "train":
            stage = "pause" if args.pause else "resume" if args.resume else "train"
        print(f"Run: {root}", flush=True)
        result = launch(cfg, recipe, root, stage)
        print(json.dumps(dict(stage=stage, run=root.name, **result), allow_nan=False))
        return
    if profile == "full" and supplied:
        raise ValueError("live source files are only valid in smoke mode")
    if args.command != "rescore":
        # The archive writer refuses aliases, including parent symlinks.
        cfg.check_outputs(settings.output_dir)
    if args.command == "inspect":
        sources = load_sources(recipe, settings, supplied) if profile == "smoke" else None
        root = new_directory(settings.output_dir)
        checksum = publish(root / "manifest.json", report)
        if sources is not None:
            plan, manifest = sources
            publish(root / "sources.json", manifest)
            publish(
                root / "development.json",
                {
                    t.key: t.manifest()
                    for name in ("rules", "selection", "confirmation")
                    for t in plan[name]
                },
            )
        print(
            json.dumps(
                dict(profile=profile, **report["counts"], sha256=checksum, directory=str(root)),
                ensure_ascii=False,
            )
        )
        return
    plan, _ = load_sources(recipe, settings, supplied)
    if args.command == "rescore":
        from .evaluation.replay import ScoreMismatch, replay

        try:
            result = replay(cfg, recipe, plan, args.trace, expected=args.sha256)
        except ScoreMismatch as exc:
            report = json.dumps(exc.report, ensure_ascii=False, allow_nan=False, indent=2)
            print(report, file=sys.stderr)
            raise SystemExit(1) from None
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return
    if args.command == "compare":
        from .runtime.artifacts import digest
        from .teacher.qualification import audit, bindings, compare

        if args.stage == "audit" and args.retain_frames:
            raise ValueError("audit is read-only; choose --retain-frames during collection")
        if (args.stage == "selection") != (args.directory is None):
            raise ValueError("only selection creates the comparison directory")
        if args.directory is not None:
            root = checked_path(args.directory)
            if not root.is_dir() or root.parent != settings.output_dir:
                raise ValueError("expected an existing local comparison directory")
        frozen = bindings(cfg, recipe, plan)
        if args.directory is None:
            root = new_directory(settings.output_dir)
        print(f"教师比较：{root}", flush=True)
        if args.stage == "audit":
            table = audit(cfg, recipe, plan, root, frozen)
        else:
            table = compare(
                cfg,
                recipe,
                plan,
                root,
                args.stage,
                frozen,
                deadline=monotonic() + recipe.smoke.max_wall_seconds,
                retain=args.retain_frames,
            )
        print(json.dumps(dict(sha256=digest(table), selected=table["report"]["selected"])))
        return
    from .pipeline.reproduce import rebuild

    if args.trial:
        trials = tuple(
            t
            for name in ("rules", "selection", "confirmation")
            for t in plan[name]
            if t.key == args.trial
        )
        if len(trials) != 1:
            raise ValueError("expected a registered development trial")
    else:
        trials = first_pairs(recipe, plan)
    root = new_directory(settings.output_dir)
    result = rebuild(
        cfg,
        trials,
        root / "starts",
        deadline=monotonic() + cfg.timeouts.startup + settings.queue_timeout,
        retain=args.retain_frames,
    )
    print(f"通过 {len(result['pairs'])} 对起点核验：{root / 'starts' / 'reconstruction.json'}")


if __name__ == "__main__":
    main()
