"""Validate and manage a local capture installation independently of the UI."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile

from .aspect import WINDOW_SIZES
from .discovery import GAME_EXE, game_running, is_supported_game, log_path as game_log_path
from .installation import (copy_new, enable_capture, preserve, read_binding,
                            window_size_of, write_text_atomic)
from .paths import data_root, prepare_data
from .reshade import inspect_reshade
from .validation import file_id, is_reparse, sha256

INSTALLER_SHA256 = "BBC176D567B1C4F68B91F1362FB24F3F607104A494F431D99427C2D819551F5A"
RESHADE_OPENGL_SHA256 = "7010EA5137DC50973E03D355D201D02562A3CE07B9B09FA2A495203EB4F426A8"
ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "IsaacVision/TestCapture"
STEAM_URI = "steam://rungameid/250900"
# Earlier add-ons cannot gate readback while the debug console is visible.
COMPATIBLE_ADDONS: set[str] = set()
_V10_ADDON = "D70C11F096FE0434A53B5779DB0EB57D066644F9051C2772853AA02E5F6446F7"
PREVIOUS_ADDONS = {
    _V10_ADDON,
    "F2E04CB15539BE081F88DA9D37F1B3BED9DAC24A7E77C3FEC4B80D6F622F4865",
    "0E1239BAE2B864378C43A796452C8DD5F8ECFC5009262E6117801862A48DCE49",
    "79F48E0D13CC0403EF6AEDD2E1A28D97673F22CF8350F374CF2B2D07EB0E739F",
    "C859AE2C01D7517D31D350146BCBFC8C489EBF59CBAAB621969510E0F3859430",
    "910B6271519E823CD70731A81AB328A472B86A9AB9E2BD3486836DACD1729511",
    "CA3F66A4E83DCC31906E4CC5FA121E9C3C50E10DE47B56C912DAB2FA66A3A9BB",
    "4717B4398658A6516DD20FEA727426846D9CEE1B92BFBA9B9AD5DD3A69145947",
    "B7107FDAB6AE790EBF7C8730E60FD42C0A29AE7C56495DA05982898A84AA115C",
    "7004F5F20E840DFCCDC5FA45CAB275319E27880B2BA9818DE16795D3FE997EEA",
    "A85DDAC8629A43F608E9B04B015FA98EDBBB792280D6C6091777192B3EBDB572",
}
INSTALLER_RELATIVE = Path("payload/ReShade_Setup_6.9.1_Addon.exe")
_ADDON = Path("IsaacVision.addon32")
_MOD = Path("mods/isaacvision_observer")
_MOD_FILES = ("main.lua", "metadata.xml")
_COMPONENTS = {_ADDON: _ADDON, **{_MOD / name: Path(_MOD.name) / name for name in _MOD_FILES}}


def check_addon(bundle: Path, digest: str) -> None:
    if digest in PREVIOUS_ADDONS:
        missing = "控制台检测" if digest == _V10_ADDON else "控制台检测和 16:9 比例检测"
        raise RuntimeError(f"旧版采集插件缺少{missing}。请退出游戏，在原目录运行助手，点击「更新采集插件」。")
    if digest not in COMPATIBLE_ADDONS and digest != sha256(bundle / "payload" / _ADDON):
        raise ValueError("游戏中的 IsaacVision.addon32 与采集包不一致，未更改该文件。")


def valid_bundle(bundle: Path, *, require_installer: bool = True) -> tuple[Path, Path]:
    """Validate required files and return the resolved bundle and installer path."""
    base = bundle.resolve(strict=True)
    if not base.is_dir():
        raise ValueError("bundle 必须是 PyInstaller onedir 目录。")
    required = [Path("IsaacVision.exe"), Path("payload/ReShade.ini")]
    required.extend(Path("payload") / name for name in _COMPONENTS.values())
    if require_installer:
        required.append(INSTALLER_RELATIVE)
    for relative in required:
        candidate = (base / relative).resolve(strict=True)
        if base not in candidate.parents or not candidate.is_file() or candidate != base / relative:
            raise ValueError(f"bundle 文件缺失或路径越界：{relative}")
    installer = base / INSTALLER_RELATIVE
    if require_installer:
        verify_installer(installer)
    return base, installer


def verify_installer(path: Path) -> Path:
    """Verify a regular installer against the pinned official release."""
    path = Path(path)
    try:
        info = path.lstat()
    except OSError as exc:
        raise ValueError("ReShade 安装器不可访问。") from exc
    if is_reparse(path) or not stat.S_ISREG(info.st_mode):
        raise ValueError("ReShade 安装器必须是普通文件。")
    if sha256(path) != INSTALLER_SHA256:
        raise ValueError("ReShade 安装包 SHA256 不匹配，已停止安装。请从官网下载 "
                         "6.9.1 with full add-on support，选择下载的原始 EXE 文件。")
    return path


def reshade_mode(game: Path) -> str:
    return inspect_reshade(game, RESHADE_OPENGL_SHA256, sha256)


def check_mod_directories(game: Path) -> None:
    """Reject unsafe ancestors before probing any files below them."""
    for path in (game / "mods", game / _MOD):
        if is_reparse(path):
            raise RuntimeError(f"此目录是链接或目录联接 (junction)，不能通过它写入观察 Mod：\n{path}\n"
                               "请核对链接目标并使用普通目录。其他 Mod 无需卸载。")
        if os.path.lexists(path) and not path.is_dir():
            raise RuntimeError(f"观察 Mod 需要普通目录，但该路径已被同名文件占用：\n{path}\n请核对后移开同名文件。")


def install_mode(game: Path) -> str:
    """Return install, reuse or reinstall, rejecting unknown file conflicts."""
    check_mod_directories(game)
    remaining = os.path.lexists(ROOT / "install.json")
    for name in _COMPONENTS:
        path = game / name
        if not os.path.lexists(path):
            continue
        if not file_id(path):
            raise RuntimeError(f"采集文件位置存在链接或同名目录，无法安全写入：\n{path}")
        remaining = True
    if remaining:
        inspect_reshade(game, RESHADE_OPENGL_SHA256, sha256, check_config=False, allow_missing_runtime=True)
        return "reinstall"
    return reshade_mode(game)


def check_storage(bundle: Path, game: Path) -> None:
    data = data_root(bundle)
    if data == game or game in data.parents or data in game.parents:
        raise ValueError("请把采集助手放在游戏目录之外，避免采集数据与游戏文件混放。")
    runs = prepare_data(bundle) / "runs"
    if shutil.disk_usage(runs).free < 30 * 1024**3 + 1_001_000_000:
        raise RuntimeError("程序所在盘余量不足。请留出 30 GiB 安全空间及本局采集空间。")


def check_install_paths(base: Path, game_dir: Path) -> tuple[Path, Path]:
    root = ROOT.resolve()
    if root == game_dir or game_dir in root.parents or root in game_dir.parents:
        raise ValueError("安装记录目录与游戏目录重叠，拒绝安装。")
    log = game_log_path(game_dir)
    for path in (log, base / "IsaacVision.exe"):
        if not re.fullmatch(r"[A-Za-z]:\\.*", str(path)) or len(str(path).encode("utf-8")) >= 4094:
            raise ValueError("请使用本机盘符路径，避免网络共享或超长路径。")
    return root, log


def installation(bundle: Path) -> dict:
    return read_binding(ROOT, bundle)


def check_encoder(codec: str) -> None:
    """Check the requested hardware path before installing or switching."""
    if codec == "lossless":
        return
    if codec != "hevc":
        raise ValueError("未知采集格式。")
    from .video import Encoder
    try:
        Encoder(256, 128).encode(bytes(256 * 128 * 4))
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError("本机 HEVC 硬件编码测试失败。请改选「无损」，"
                           "或检查 NVIDIA 显卡和驱动。\n" + str(exc)[:200]) from exc


def switch_codec(bundle: Path, codec: str, *, expected: dict) -> None:
    """Change only the next session's codec on the installation shown in the UI."""
    def recheck() -> dict:
        if game_running():
            raise RuntimeError("游戏正在运行或无法确认进程状态。请退出游戏后再切换采集格式。")
        config = installation(bundle)
        if config != expected:
            raise RuntimeError("安装记录已变化，请核对当前格式后重试。")
        return config

    config = recheck()
    if codec == config["codec"]:
        return
    check_encoder(codec)
    # The game or a second assistant can start while NVENC initializes.
    config = recheck()
    text = json.dumps({**config, "codec": codec}, ensure_ascii=False, indent=2, allow_nan=False)
    write_text_atomic(ROOT / "install.json", text + "\n", replace=True)


def needs_update(game: Path) -> bool:
    addon = game / _ADDON
    return bool(file_id(addon) and sha256(addon) in PREVIOUS_ADDONS)


def update_addon(bundle: Path) -> None:
    """Replace only a verified previous version, after rechecking its identity."""
    game = Path(installation(bundle)["game_dir"]).resolve(strict=True)
    if game_running() or not is_supported_game(game):
        raise RuntimeError("请退出游戏，并确认游戏版本与安装记录一致。")
    base, _ = valid_bundle(bundle, require_installer=False)
    source, target = base / "payload" / _ADDON, game / _ADDON
    identity = file_id(target)
    if not identity or not needs_update(game):
        raise RuntimeError("未找到受支持的旧版采集插件，原文件已保留。")
    digest = sha256(source)
    if digest in PREVIOUS_ADDONS:
        raise RuntimeError("程序包内仍为旧插件，请完整解压新版测试包。")
    fd, name = tempfile.mkstemp(dir=game, prefix=".iv-update-")
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as temp, source.open("rb") as src:
            shutil.copyfileobj(src, temp)
        if (sha256(staged) != digest or game_running() or file_id(target) != identity
                or not needs_update(game)):
            raise RuntimeError("游戏已启动或插件在更新期间发生变化，已取消更新。")
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def _checked_window_size(window_size: object) -> str:
    if not isinstance(window_size, str) or window_size not in WINDOW_SIZES:
        raise ValueError("未知窗口尺寸；请选择保留游戏窗口或预设尺寸。")
    return window_size


def _save_window_size(bundle: Path, window_size: str, *, expected: dict) -> None:
    """Persist the selected window size unless the activation changed."""
    current = installation(bundle)
    if current != expected:
        raise RuntimeError("安装记录已变化，已取消保存窗口尺寸；请重新确认后再启动。")
    if "window_size" in current and current["window_size"] == window_size:
        return
    updated = {**current, "window_size": window_size}
    text = json.dumps(updated, ensure_ascii=False, indent=2, allow_nan=False)
    write_text_atomic(ROOT / "install.json", text + "\n", replace=True)


def launch_game(bundle: Path, window_size: str | None = None) -> None:
    """Launch the registered Steam app without running either installer.

    Notes:
        ``window_size`` selects the validated window policy for this and later
        launches; ``None`` keeps the existing record's choice (``keep`` when
        absent). The choice is written atomically only after every installation
        check passes and before Steam is invoked. Invalid choices or a record
        changed concurrently abort without launching or overwriting the record.
    """
    if window_size is not None:
        window_size = _checked_window_size(window_size)
    config = installation(bundle)
    selected = window_size if window_size is not None else window_size_of(config)
    if game_running():
        raise RuntimeError("游戏已在运行或无法确认进程状态，请检查 Steam 和系统托盘。")
    game = Path(config["game_dir"]).resolve()
    if not is_supported_game(game):
        raise RuntimeError("游戏路径或版本已改变，无法使用当前采集组件。")
    if game_log_path(game) != Path(config["log_path"]):
        raise RuntimeError("游戏日志路径已变更，请检查安装记录。")
    if reshade_mode(game) != "reuse":
        raise RuntimeError("未找到已安装的 ReShade，请检查游戏目录。")
    addon = game / _ADDON
    if not file_id(addon):
        raise RuntimeError("采集插件缺失或路径异常，请检查原安装目录。")
    check_addon(bundle, sha256(addon))
    check_mod_directories(game)
    observer = game / _MOD / "main.lua"
    if not file_id(observer) or sha256(observer) != sha256(bundle / "payload" / _MOD.name / "main.lua"):
        raise RuntimeError("观察 Mod 缺失或版本不匹配，请检查原安装目录。")
    check_storage(bundle, game)
    if game_running():
        raise RuntimeError("游戏已在运行或无法确认进程状态，请检查 Steam 和系统托盘。")
    _save_window_size(bundle, selected, expected=config)
    try:
        os.startfile(STEAM_URI)
    except OSError as exc:
        raise RuntimeError("无法调用 Steam，请确认已安装 Steam，也可直接从游戏库启动。") from exc


def _install_runtime(base: Path, game: Path, installer: Path, external: Path | None) -> dict:
    """Run the pinned installer from the template directory and verify its output."""
    with ExitStack() as stack:
        if external is not None:
            temp = stack.enter_context(tempfile.TemporaryDirectory(prefix="isaacvision-reshade-"))
            installer = Path(temp) / INSTALLER_RELATIVE.name
            copy_new(external, installer)
            verify_installer(installer)
        result = subprocess.run(
            [str(installer), "--headless", "--api", "opengl", str(game / GAME_EXE)],
            cwd=str(base / "payload"), capture_output=True, text=True, encoding="mbcs",
            errors="replace", timeout=180, check=False, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        sidecars = {name: file_id(game / name) for name in ("ReShade.log", "ReShade.ini", "ReShadePreset.ini")}
    if result.returncode:
        raise RuntimeError(f"ReShade 官方安装器失败（退出码 {result.returncode}）。")
    dll = game / "opengl32.dll"
    if not file_id(dll) or sha256(dll) != RESHADE_OPENGL_SHA256:
        raise RuntimeError("官方安装后的 opengl32.dll 缺失或 SHA256 不匹配；拒绝启用。")
    ini = game / "ReShade.ini"
    source = base / "payload" / ini.name
    if os.path.lexists(ini):
        if not sidecars[ini.name] or file_id(ini) != sidecars[ini.name]:
            raise RuntimeError("ReShade.ini 不是普通文件或是链接；为避免覆盖外部目标，安装停止。")
        write_text_atomic(ini, source.read_bytes().decode("utf-8"), replace=True)
    else:
        copy_new(source, ini)
    sidecars[ini.name] = file_id(ini)
    return sidecars


def _rollback(game: Path, created: dict[Path, tuple[str | None, str] | None]) -> list[str]:
    """Remove only unchanged files from this attempt; report leftovers."""
    for path, signature in reversed(created.items()):
        try:
            if game not in path.resolve().parents or is_reparse(path):
                continue
            if signature is None:
                path.rmdir()
            elif signature[0] and file_id(path) == signature[0] and sha256(path) == signature[1]:
                path.unlink()
        except OSError:
            continue
    return [str(p) for p in created if os.path.lexists(p)]


def install(bundle: Path, game_dir: Path, codec: str, *, installer_path: Path | None = None,
            expected_mode: str | None = None) -> None:
    """Install or reuse a compatible runtime, then activate the worker last."""
    if codec not in ("hevc", "lossless"):
        raise ValueError("未知采集格式。")
    game = game_dir.resolve(strict=True)
    if not is_supported_game(game):
        raise ValueError("游戏文件 SHA256 不符合唯一允许版本。")
    if game_running():
        raise RuntimeError("检测到游戏正在运行；请退出游戏后再安装或卸载。")
    mode = install_mode(game)
    if mode == "reinstall":
        raise RuntimeError(f"检测到已有采集组件或安装记录。请重新点击「安装并启动」并确认重装：\n{game}")
    if expected_mode is not None and mode != expected_mode:
        raise RuntimeError("ReShade 安装状态已改变，请重新确认。")
    external = verify_installer(installer_path) if mode == "install" and installer_path is not None else None
    base, installer = valid_bundle(bundle, require_installer=mode == "install" and external is None)
    payload = base / "payload"
    if sha256(payload / _ADDON) in PREVIOUS_ADDONS:
        raise RuntimeError("程序包内仍为旧插件，请完整解压新版测试包。")
    root, log = check_install_paths(base, game)
    if any(os.path.lexists(root / name) for name in ("worker.txt", "install.json", "logpath.txt")):
        raise RuntimeError("已有试采安装记录，请先用原测试包卸载。")
    check_storage(base, game)
    root.mkdir(parents=True, exist_ok=True)
    if install_mode(game) != mode or game_running():
        raise RuntimeError("游戏进程或组件已改变，请重新点击「安装并启动」确认。")
    created = {}
    runtime_started = False
    try:
        for relative, source in _COMPONENTS.items():
            target = game / relative
            if relative.parent == _MOD:
                check_mod_directories(game)
                if not target.parent.exists():
                    target.parent.mkdir(parents=True)
                    created[target.parent] = None
                check_mod_directories(game)
            digest = sha256(payload / source)
            copy_new(payload / source, target)
            created[target] = (file_id(target), digest)
        sidecars = {}
        if mode == "install":
            runtime_started = True
            dll, ini = game / "opengl32.dll", game / "ReShade.ini"
            try:
                sidecars = _install_runtime(base, game, installer, external)
            finally:
                created[dll] = (file_id(dll), RESHADE_OPENGL_SHA256)
                created[ini] = (file_id(ini), sha256(payload / ini.name))
        enable_capture(root, base, game, log, codec, mode, sidecars)
    except BaseException as exc:
        remaining = _rollback(game, created)
        if runtime_started:
            remaining.extend(str(game / n) for n in ("ReShade.log", "ReShadePreset.ini")
                             if os.path.lexists(game / n))
        if remaining and isinstance(exc, Exception):
            raise RuntimeError(f"{exc}\n安装未激活，以下文件需要核对：\n" + "\n".join(remaining)) from exc
        raise


def uninstall(bundle: Path, *, confirm_backup: Callable[[Path], bool] | None = None,
              expected: dict | None = None) -> str:
    """Disable this binding and remove only identified components."""
    if game_running():
        raise RuntimeError("检测到游戏正在运行；请退出游戏后再卸载。")
    base, _ = valid_bundle(bundle, require_installer=False)
    root = ROOT.resolve()
    config = read_binding(root, base, uninstall=True)
    if expected is not None and config != expected:
        raise RuntimeError("安装记录已变化，请重新确认。")
    game = Path(config["game_dir"]).resolve(strict=True)
    if game != Path(config["game_dir"]) or not is_supported_game(game):
        raise RuntimeError("安装记录中的游戏路径或版本已改变，未清理文件。")
    (root / "worker.txt").unlink(missing_ok=True)
    retained: list[str] = []
    payload = base / "payload"

    def remove_known(path: Path, allowed: set[str]) -> None:
        if file_id(path) and sha256(path) in allowed:
            path.unlink()
        elif os.path.lexists(path):
            retained.append(str(path))

    remove_known(game / _ADDON, PREVIOUS_ADDONS | COMPATIBLE_ADDONS | {sha256(payload / _ADDON)})
    owned = config.get("reshade_mode") == "install"
    if owned:
        remove_known(game / "opengl32.dll", {RESHADE_OPENGL_SHA256})
        ini = game / "ReShade.ini"
        if file_id(ini) and sha256(ini) == sha256(payload / ini.name):
            ini.unlink()
        for path in (ini, game / "ReShade.log", game / "ReShadePreset.ini"):
            preserve(path, config.get("sidecars", {}), retained, confirm_backup)
    mod = game / _MOD
    try:
        check_mod_directories(game)
    except (OSError, RuntimeError):
        retained.append(str(mod))
    else:
        for name in _MOD_FILES:
            remove_known(mod / name, {sha256(payload / mod.name / name)})
        try:
            mod.rmdir()
        except OSError:
            if mod.exists():
                retained.append(str(mod))
    for name in ("logpath.txt", "install.json"):
        (root / name).unlink(missing_ok=True)
    if retained:
        return "已停用。下列备份或无法确认归属的文件已保留：\n" + "\n".join(retained)
    if not owned:
        return "已停用并移除采集插件和观察 Mod。原有 ReShade 及配置均已保留。"
    return "已停用并清理哈希匹配的本工具插件、官方 DLL 与模板配置。"
