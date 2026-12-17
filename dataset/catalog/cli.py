"""CLI for generating and validating the case catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from .builder import build_catalog
from .coverage import validate_catalog
from .paths import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CASES_PATH,
    DEFAULT_GAME_DIR,
    DEFAULT_REPORT_PATH,
    SCHEMA_PATH,
)


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cmd_generate(args: argparse.Namespace) -> int:
    catalog = build_catalog(
        game_dir=Path(args.game_dir),
        cache_dir=Path(args.cache_dir),
        schema_path=Path(args.schema),
    )
    report = validate_catalog(catalog, schema_path=Path(args.schema))
    _write_json(Path(args.out), catalog)
    report_path = Path(args.report) if args.report else None
    if report_path is not None:
        _write_json(report_path, report)
    print(
        f"generated {catalog['counts']['total']} cases -> {args.out}"
        + (f"; report -> {report_path}" if report_path else "")
    )
    print(json.dumps({
        "passed": report["passed"],
        "errors": report["errors"],
        "counts": catalog["counts"],
        "schema_coverage_summary": report["schema_coverage_summary"],
        "docs_cross_check": report["docs_cross_check"],
    }, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


def cmd_validate(args: argparse.Namespace) -> int:
    catalog_path = Path(args.cases)
    if not catalog_path.exists():
        print(json.dumps({"passed": False, "errors": [f"文件不存在: {catalog_path}"]}, ensure_ascii=False, indent=2))
        return 1
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    report = validate_catalog(catalog, schema_path=Path(args.schema))
    if args.check_rebuild:
        rebuilt = build_catalog(
            game_dir=Path(args.game_dir),
            cache_dir=Path(args.cache_dir),
            schema_path=Path(args.schema),
        )
        if rebuilt != catalog:
            report["errors"].append("重新生成的 catalog 与现有 cases.json 不一致")
            report["passed"] = False
    if args.report:
        _write_json(Path(args.report), report)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({
            "passed": report["passed"],
            "errors": report["errors"],
            "counts": report["counts"],
            "schema_coverage_summary": report["schema_coverage_summary"],
            "docs_cross_check": report["docs_cross_check"],
        }, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


def cmd_stats(args: argparse.Namespace) -> int:
    catalog_path = Path(args.cases)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    out = {
        "counts": catalog.get("counts"),
        "source_data_counts": catalog.get("source_data_counts"),
        "exclusions": len(catalog.get("exclusions") or []),
        "pending": len(catalog.get("pending") or []),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="IsaacVision case catalog (step 2)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate", help="从本地游戏数据生成 cases.json 与覆盖报告")
    p.add_argument("--game-dir", default=str(DEFAULT_GAME_DIR))
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--schema", default=str(SCHEMA_PATH))
    p.add_argument("--out", default=str(DEFAULT_CASES_PATH))
    p.add_argument("--report", default=str(DEFAULT_REPORT_PATH))
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("validate", help="校验 cases.json 结构、枚举覆盖与可选重建一致性")
    p.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    p.add_argument("--schema", default=str(SCHEMA_PATH))
    p.add_argument("--game-dir", default=str(DEFAULT_GAME_DIR))
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--check-rebuild", action="store_true", help="重新生成并与文件逐项比较")
    p.add_argument("--report", default=None)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("stats", help="输出 cases.json 统计信息")
    p.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    p.set_defaults(func=cmd_stats)

    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)
