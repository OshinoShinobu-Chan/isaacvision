#!/usr/bin/env python3
"""离线检查/构造《以撒的结合：忏悔》v1.7.9b 全解锁存档模板。

只处理本地 persistentgamedata 文件，不启动游戏。
已按 v1.7.9b 存档布局（Higeners/isaacunlocker 使用的偏移与校验算法）
验证并构造全成就（637 项）+ 全收集品（717 个有效项）模板。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import struct
import sys
from pathlib import Path

HEADER = b"ISAACNGSAVE09R"
ACHIEVEMENT_OFFSET = 33
ACHIEVEMENTS_TOTAL = 637
ITEMS_OFFSET = 0xABB
ITEMS_RAW_LEN = 732
# 1-based positions in the raw item flag array that are dummy/unused bytes.
ITEM_SKIP_POSITIONS = (43, 59, 61, 235, 587, 613, 620, 630, 648, 656, 662, 666, 714, 715, 718)
ITEMS_TOTAL = ITEMS_RAW_LEN - len(ITEM_SKIP_POSITIONS)
CHECKSUM_RANGE_START = 0x10

# 256-entry CRC table used by Repentance save files.  Stored compactly as
# little-endian uint32s; verified against known-valid Repentance saves.
_CRC_TABLE_B64 = (
    "AAAAAJYwBwksYQ4SulEJGxnEbf+P9Gr2NaVj7aOVZOQyiNv+pLjc9x7p1eyI2dLlK0y2Ab18sQgHLbgTkR2/GmQQt/3yILD0SHG5"
    "795BvuZ91NoC6+TdC1G11BDHhdMZVphsA8Coawp6+WIR7MllGE9cAfzZbAb1Yz0P7vUNCOfIIG77XhBp8uRBYOlycWfg0eQDBEfU"
    "BA39hQ0Wa7UKH/qotQVsmLIM1sm7F0D5vB7jbNj6dVzf888N1uhZPdHhrDDZBjoA3g+AUdcUFmHQHbX0tPkjxLPwmZW66w+lveKe"
    "uAL4CIgF8bLZDOok6Qvjh3xvBxFMaA6rHWEVPS1mHJBB3PYGcdv/vCDS5CoQ1e2JhbEJH7W2AKXkvxsz1LgSoskHCDT5AAGOqAka"
    "GJgOE7sNavctPW3+l2xk5QFcY+z0UWsLYmFsAtgwZRlOAGIQ7ZUG9HulAf3B9AjmV8QP78bZsPVQ6bf86ri+53yIue7fHd0KSS3a"
    "A/N80xhlTNQRWGGyDc5RtQR0ALwf4jC7FkGl3/LXldj7bcTR4Pv01ulq6Wnz/Nlu+kaIZ+HQuGDocy0EDOUdAwVfTAoeyXwNFzxx"
    "BfCqQQL5EBAL4oYgDOsltWgPs4VvBgnUZh2f5GEUDvneDpjJ2QcimNActKjXFRc9s/GBDbT4O1y9461suuogg7jttrO/5Azitv+a"
    "0rH2OUfVEq930hsVJtsAgxbcCRILYxOEO2QaPmptAahaaggLzw7snf8J5SeuAP6xngf3RJMPENKjCBlo8gEC/sIGC11XYu/LZ2Xm"
    "cTZs/ecGa/R2G9Tu4CvT51p62vzMSt31b9+5EfnvvhhDvrcD1Y6wCuij1hZ+k9EfxMLYBFLy3w3xZ7vpZ1e84N0GtftLNrLy2isN"
    "6EwbCuH2SgP6YHoE88PvYBdV32ce745uBXm+aQyMs2HrGoNm4qDSb/k24mjwlXcMFANHCx25FgIGLyYFD747uhUoC70cklq0BwRq"
    "sw6n/9fqMc/Q44ue2fgdrt7xsMJkGybyYxKco2oJCpNtAKkGCeQ/Ng7thWcH9hNXAP+CSr/lFHq47K4rsfc4G7b+m47SGg2+1RO3"
    "79wIId/bAdTS0+ZC4tTv+LPd9G6D2v3NFr4ZWya5EOF3sAt3R7cC5loIGHBqDxHKOwYKXAsBA/+eZedprmLu0/9r9UXPbPx44grg"
    "7tIN6VSDBPLCswP7YSZnH/cWYBZNR2kN23duBEpq0R7cWtYXZgvfDPA72AVTrrzhxZ676H/PsvPp/7X6HPK9HYrCuhQwk7MPpqO0"
    "BgU20OKTBtfrKVfe8L9n2fkuembjuEph6gIbaPGUK2/4N74LHKGODBUb3wUOje8CBw=="
)
_CRC_TABLE = struct.unpack("<256I", base64.b64decode(_CRC_TABLE_B64))
_ITEM_VALID_INDICES = tuple(i for i in range(ITEMS_RAW_LEN) if i + 1 not in ITEM_SKIP_POSITIONS)


def checksum(data: bytes) -> int:
    """Repentance save-file checksum (matches in-game persisted values)."""
    check = 0x01234589  # bitwise NOT of 0xFEDCBA76
    for value in data:
        check = _CRC_TABLE[((check & 0xFF) ^ value)] ^ (check >> 8)
    return (~check) & 0xFFFFFFFF


def parse_save(data: bytes) -> dict:
    if len(data) < ITEMS_OFFSET + ITEMS_RAW_LEN + 4:
        raise ValueError(f"存档长度过短: {len(data)}")
    if not data.startswith(HEADER):
        raise ValueError(f"存档头不匹配: {data[:16]!r}")
    stored = struct.unpack_from("<I", data, len(data) - 4)[0]
    actual = checksum(data[CHECKSUM_RANGE_START:-4])
    achievements = data[ACHIEVEMENT_OFFSET:ACHIEVEMENT_OFFSET + ACHIEVEMENTS_TOTAL]
    items_raw = data[ITEMS_OFFSET:ITEMS_OFFSET + ITEMS_RAW_LEN]
    item_flags = bytes(items_raw[i] for i in _ITEM_VALID_INDICES)
    return {
        "size": len(data),
        "header": data[:16].decode("ascii", errors="replace"),
        "checksum_ok": stored == actual,
        "stored_checksum": f"{stored:08x}",
        "computed_checksum": f"{actual:08x}",
        "achievements_unlocked": sum(v != 0 for v in achievements),
        "achievements_total": ACHIEVEMENTS_TOTAL,
        "ach_consistent": set(achievements) <= {0, 1},
        "items_unlocked": sum(v != 0 for v in item_flags),
        "items_total": ITEMS_TOTAL,
        "items_consistent": set(item_flags) <= {0, 1},
        "all_achievements_unlocked": all(v == 1 for v in achievements),
        "all_items_unlocked": all(v == 1 for v in item_flags),
    }


def inspect_file(path: Path) -> dict:
    info = parse_save(path.read_bytes())
    info["path"] = str(path)
    info["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return info


def is_full_unlock(info: dict) -> bool:
    return (
        info["checksum_ok"]
        and info["ach_consistent"]
        and info["items_consistent"]
        and info["all_achievements_unlocked"]
        and info["all_items_unlocked"]
    )


def build_unlocked(data: bytes) -> bytes:
    """Return a copy with every achievement and every valid item flag set."""
    parse_save(data)  # validate header/length
    out = bytearray(data)
    out[ACHIEVEMENT_OFFSET:ACHIEVEMENT_OFFSET + ACHIEVEMENTS_TOTAL] = b"\x01" * ACHIEVEMENTS_TOTAL
    for idx in _ITEM_VALID_INDICES:
        out[ITEMS_OFFSET + idx] = 1
    new_checksum = checksum(bytes(out[CHECKSUM_RANGE_START:-4]))
    struct.pack_into("<I", out, len(out) - 4, new_checksum)
    return bytes(out)


def write_template(base: Path, out_dir: Path, slots: int = 3) -> list[dict]:
    data = build_unlocked(base.read_bytes())
    info = parse_save(data)
    if not is_full_unlock(info) or info["size"] != len(data):
        raise RuntimeError("生成的存档未通过全解锁校验")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for slot in range(1, slots + 1):
        path = out_dir / f"rep_persistentgamedata{slot}.dat"
        path.write_bytes(data)
        results.append(inspect_file(path))
    return results


def cmd_inspect(args: argparse.Namespace) -> int:
    for name in args.paths:
        path = Path(name)
        try:
            info = inspect_file(path)
            print(json.dumps(info, ensure_ascii=False, indent=2))
        except (OSError, ValueError) as exc:
            print(f"ERROR {path}: {exc}", file=sys.stderr)
            return 1
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    failed = False
    for name in args.paths:
        path = Path(name)
        try:
            info = inspect_file(path)
        except (OSError, ValueError) as exc:
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            failed = True
            continue
        ok = info["checksum_ok"] and info["ach_consistent"] and info["items_consistent"]
        if args.full:
            ok = ok and is_full_unlock(info)
        if ok:
            print(
                f"OK {path}: achievements={info['achievements_unlocked']}/{info['achievements_total']} "
                f"items={info['items_unlocked']}/{info['items_total']} checksum={info['computed_checksum']}"
            )
        else:
            print(f"FAIL {path}: {info}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


def cmd_build_template(args: argparse.Namespace) -> int:
    results = write_template(Path(args.base), Path(args.out_dir), args.slots)
    for info in results:
        print(
            f"wrote {info['path']}: sha256={info['sha256']} "
            f"achievements={info['achievements_unlocked']}/{info['achievements_total']} "
            f"items={info['items_unlocked']}/{info['items_total']} checksum_ok={info['checksum_ok']}"
        )
    if not args.no_manifest:
        manifest = {
            "version": "1.7.9b",
            "header": results[0]["header"],
            "base_sha256": hashlib.sha256(Path(args.base).read_bytes()).hexdigest(),
            "template_sha256": results[0]["sha256"],
            "slots": len(results),
            "achievements": results[0]["achievements_total"],
            "items": results[0]["items_total"],
            "checksum_ok": True,
        }
        manifest_path = Path(args.out_dir) / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(f"wrote {manifest_path}")
    return 0


def cmd_verify_template(args: argparse.Namespace) -> int:
    out_dir = Path(args.dir)
    failed = False
    hashes = set()
    for slot in range(1, args.slots + 1):
        path = out_dir / f"rep_persistentgamedata{slot}.dat"
        if not path.exists():
            print(f"FAIL missing {path}", file=sys.stderr)
            failed = True
            continue
        info = inspect_file(path)
        ok = is_full_unlock(info)
        hashes.add(info["sha256"])
        print(
            f"{'OK' if ok else 'FAIL'} {path}: achievements={info['achievements_unlocked']}/"
            f"{info['achievements_total']} items={info['items_unlocked']}/{info['items_total']} "
            f"checksum={info['checksum_ok']} sha256={info['sha256'][:16]}…"
        )
        failed = failed or not ok
    if len(hashes) > 1:
        print("FAIL template slot files differ", file=sys.stderr)
        failed = True
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect", help="解析并输出存档信息")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("verify", help="校验校验和/解锁项；--full 要求全解锁")
    p.add_argument("paths", nargs="+")
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("build-template", help="从有效 Repentance 存档生成全解锁槽位模板")
    p.add_argument("--base", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--slots", type=int, default=3)
    p.add_argument("--no-manifest", action="store_true")
    p.set_defaults(func=cmd_build_template)

    p = sub.add_parser("verify-template", help="校验模板目录中 1..N 号槽位")
    p.add_argument("--dir", required=True)
    p.add_argument("--slots", type=int, default=3)
    p.set_defaults(func=cmd_verify_template)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
