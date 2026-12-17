#!/usr/bin/env python3
"""轻量级 Isaac 实例管理（Wine + Xvfb + Goldberg emulator）。

每个实例独占一个 Xvfb 显示和一个隔离的 Wine 前缀，但通过硬链接共享只读的游戏资源
与 Wine 系统文件，因此单个实例的额外磁盘占用很小，适合并行运行多个游戏本体。
"""
import argparse
import getpass
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isaac_save  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ENV = ROOT / "runs" / "env"
INSTANCES = ROOT / "runs" / "instances"
WINE = ENV / "wine" / "bin" / "wine"
WINESERVER = ENV / "wine" / "bin" / "wineserver"
XVFB = ENV / "xvfb" / "Xvfb"
XDOTOOL = ENV / "xdotool"
XDO_LIB = ENV / "lib"
GAME_TEMPLATE = ROOT / "runs" / "game"
PREFIX_TEMPLATE = ENV / "prefix_template"
SAVE_TEMPLATE_DIR = ROOT / "runs" / "templates" / "full_unlock"
# Wine creates/uses the Windows user directory named after the current Unix user.
WINE_USER = os.environ.get("ISAACVISION_WINE_USER") or getpass.getuser()
SAVE_SUBDIR = Path("drive_c/users") / WINE_USER / "Documents/My Games/Binding of Isaac Repentance"
SAVE_SLOTS = 3
SCREEN = "854x480x24"
WINDOW_NAME = "Binding of Isaac: Repentance"
CAPTURE_OPTIONS = {
    "EnableMods": "1",
    "EnableDebugConsole": "1",
    "SteamCloud": "0",
}


def inst_dir(name: str) -> Path:
    return INSTANCES / name


def read_text(path: Path, default=""):
    try:
        return path.read_text().strip()
    except OSError:
        return default


def patch_options_ini(path: Path, overrides: dict[str, str] | None = None) -> None:
    """在 [Options] 中设置采集所需配置，保留其它已有键值。"""
    overrides = overrides or CAPTURE_OPTIONS
    lines = path.read_text().splitlines() if path.exists() else ["[Options]"]
    section = None
    seen = set()
    out = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if section == "Options":
                for key, value in overrides.items():
                    if key not in seen:
                        out.append(f"{key}={value}")
                        seen.add(key)
            section = stripped[1:-1]
            out.append(line)
            continue
        if section == "Options" and "=" in line:
            key = line.split("=", 1)[0].strip()
            if key in overrides:
                out.append(f"{key}={overrides[key]}")
                seen.add(key)
                continue
        out.append(line)
    if section == "Options":
        for key, value in overrides.items():
            if key not in seen:
                out.append(f"{key}={value}")
                seen.add(key)
    path.write_text("\n".join(out) + "\n")


def install_full_unlock(prefix: Path) -> None:
    """把全解锁模板复制到实例独立前缀并启用控制台/mod。"""
    save_dir = prefix / SAVE_SUBDIR
    save_dir.mkdir(parents=True, exist_ok=True)
    for slot in range(1, SAVE_SLOTS + 1):
        name = f"rep_persistentgamedata{slot}.dat"
        src = SAVE_TEMPLATE_DIR / name
        if not src.exists():
            sys.exit(f"缺少全解锁存档模板: {src}（先运行 scripts/isaac_save.py build-template）")
        info = isaac_save.inspect_file(src)
        if not isaac_save.is_full_unlock(info):
            sys.exit(f"全解锁存档模板校验失败: {src}")
        shutil.copyfile(src, save_dir / name)
    patch_options_ini(save_dir / "options.ini")
    print(f"installed full-unlock save template from {SAVE_TEMPLATE_DIR}")


def display_in_use(d: int) -> bool:
    if Path(f"/tmp/.X11-unix/X{d}").exists():
        return True
    if INSTANCES.exists():
        for p in INSTANCES.iterdir():
            if read_text(p / "display") == str(d):
                pid = read_text(p / "xvfb.pid")
                if pid and Path(f"/proc/{pid}").exists():
                    return True
    return False


def hardlink_clone(src: Path, dst: Path):
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run(["cp", "-al", str(src), str(dst)], check=True)


def break_hardlink(path: Path):
    if not path.exists():
        return
    tmp = path.with_name(path.name + ".copy")
    shutil.copyfile(path, tmp)
    tmp.replace(path)


def get_window(name: str, display: str, timeout=10.0):
    env = dict(os.environ, DISPLAY=display, LD_LIBRARY_PATH=str(XDO_LIB))
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = subprocess.run([str(XDOTOOL), "search", "--name", WINDOW_NAME],
                           env=env, capture_output=True, text=True)
        ids = [x for x in r.stdout.split() if x]
        if ids:
            return ids[-1]
        time.sleep(0.25)
    raise RuntimeError(f"未找到游戏窗口: {WINDOW_NAME}")


def cmd_start(args):
    name = args.name
    d = inst_dir(name)
    if d.exists() and not args.recreate:
        sys.exit(f"实例已存在: {d}（加 --recreate 重新创建）")
    if d.exists():
        cmd_stop(argparse.Namespace(name=name))
        shutil.rmtree(d)
    d.mkdir(parents=True)

    if args.display is not None:
        disp = args.display
        if display_in_use(disp):
            sys.exit(f"显示编号 :{disp} 已被占用")
    else:
        disp = 100
        while display_in_use(disp):
            disp += 1
    (d / "display").write_text(str(disp))

    # 1) 硬链接克隆 Wine 前缀，并断开会被运行时修改的小文件
    prefix = d / "prefix"
    hardlink_clone(PREFIX_TEMPLATE, prefix)
    for f in ("system.reg", "user.reg", "userdef.reg", ".update-timestamp"):
        break_hardlink(prefix / f)
    users_dir = prefix / "drive_c" / "users"
    user_dir = users_dir / WINE_USER
    user_copy = users_dir / (WINE_USER + ".new")
    if not user_dir.exists():
        # The packaged prefix template was created under user "pzj"; seed the
        # active Wine user's profile from it before detaching the directory.
        seed_dir = users_dir / "pzj"
        if seed_dir.exists():
            shutil.copytree(seed_dir, user_copy, symlinks=True)
        else:
            user_copy.mkdir(parents=True)
    else:
        shutil.copytree(user_dir, user_copy, symlinks=True)
    if user_copy.exists():
        if user_dir.exists():
            shutil.rmtree(user_dir)
        user_copy.rename(user_dir)

    # 1b) 写入全解锁存档模板，并为该实例开启控制台/mod
    install_full_unlock(prefix)

    # 2) 硬链接克隆游戏目录，savedatapath.txt 由实例自己生成
    game = d / "game"
    hardlink_clone(GAME_TEMPLATE, game)
    savedata = game / "savedatapath.txt"
    if savedata.exists():
        savedata.unlink()

    # 3) 启动 Xvfb
    with open(d / "xvfb.log", "wb") as log:
        xvfb = subprocess.Popen(
            [str(XVFB), f":{disp}", "-screen", "0", SCREEN, "-ac", "-nolisten", "tcp"],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (d / "xvfb.pid").write_text(str(xvfb.pid))
    for _ in range(50):
        if Path(f"/tmp/.X11-unix/X{disp}").exists():
            break
        time.sleep(0.1)
    else:
        sys.exit("Xvfb 启动失败")

    # 4) 启动游戏
    env = dict(os.environ)
    env.update({
        "WINEPREFIX": str(prefix),
        "DISPLAY": f":{disp}",
        "WINEDLLOVERRIDES": "winemenubuilder.exe=d;winegstreamer=",
        "WINEDEBUG": "-all",
        "LIBGL_ALWAYS_SOFTWARE": "1",
    })
    with open(d / "wine.log", "wb") as log:
        wine = subprocess.Popen(
            [str(WINE), "isaac-ng.exe"], cwd=str(game), env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (d / "wine.pid").write_text(str(wine.pid))
    print(f"started {name}: display=:{disp} prefix={prefix} game={game} pid={wine.pid}")


def cmd_shot(args):
    d = inst_dir(args.name)
    disp = read_text(d / "display")
    if not disp:
        sys.exit(f"实例不存在或未启动: {args.name}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["import", "-display", f":{disp}", "-window", "root", str(out)], check=True)
    print(str(out))


def cmd_key(args):
    d = inst_dir(args.name)
    disp = f":{read_text(d / 'display')}"
    env = dict(os.environ, DISPLAY=disp, LD_LIBRARY_PATH=str(XDO_LIB))
    win = get_window(args.name, disp)
    for keys in args.keys:
        subprocess.run([str(XDOTOOL), "key", "--window", win, "--delay", "100",
                        "--clearmodifiers", *keys.split()], env=env, check=True)
        time.sleep(args.delay)


def cmd_hold(args):
    d = inst_dir(args.name)
    disp = f":{read_text(d / 'display')}"
    env = dict(os.environ, DISPLAY=disp, LD_LIBRARY_PATH=str(XDO_LIB))
    win = get_window(args.name, disp)
    for k in args.keys:
        subprocess.run([str(XDOTOOL), "keydown", "--window", win, k], env=env, check=True)
    time.sleep(args.seconds)
    for k in args.keys:
        subprocess.run([str(XDOTOOL), "keyup", "--window", win, k], env=env, check=True)


def cmd_stop(args):
    d = inst_dir(args.name)
    if not d.exists():
        return
    prefix = d / "prefix"
    env = dict(os.environ, WINEPREFIX=str(prefix), WINEDLLOVERRIDES="winemenubuilder.exe=d;winegstreamer=")
    subprocess.run([str(WINESERVER), "-k"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for pf in ("wine.pid", "xvfb.pid"):
        p = d / pf
        pid = read_text(p)
        if pid:
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        p.unlink(missing_ok=True)
    print(f"stopped {args.name}")


def cmd_list(args):
    if not INSTANCES.exists():
        return
    for d in sorted(INSTANCES.iterdir()):
        if not d.is_dir():
            continue
        xpid = read_text(d / "xvfb.pid")
        wpid = read_text(d / "wine.pid")
        xs = "up" if xpid and Path(f"/proc/{xpid}").exists() else "down"
        ws = "up" if wpid and Path(f"/proc/{wpid}").exists() else "down"
        print(f"{d.name}\tdisplay=:{read_text(d / 'display')}\txvfb={xs}\twine={ws}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("start")
    p.add_argument("name")
    p.add_argument("--display", type=int, default=None)
    p.add_argument("--recreate", action="store_true")
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("shot")
    p.add_argument("name")
    p.add_argument("out")
    p.set_defaults(func=cmd_shot)

    p = sub.add_parser("key")
    p.add_argument("name")
    p.add_argument("keys", nargs="+")
    p.add_argument("--delay", type=float, default=0.4)
    p.set_defaults(func=cmd_key)

    p = sub.add_parser("hold")
    p.add_argument("name")
    p.add_argument("seconds", type=float)
    p.add_argument("keys", nargs="+")
    p.set_defaults(func=cmd_hold)

    p = sub.add_parser("stop")
    p.add_argument("name")
    p.set_defaults(func=cmd_stop)

    p = sub.add_parser("list")
    p.set_defaults(func=cmd_list)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
