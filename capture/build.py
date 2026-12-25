"""Build an unsigned Windows test bundle for local use or a transfer ZIP."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import distribution
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
OUT = ROOT / "runs" / "capture"
INSTALLER = "ReShade_Setup_6.9.1_Addon.exe"
SDK = "reshade-6.9.1"
ASSETS = {
    INSTALLER: ("https://reshade.me/downloads/" + INSTALLER,
                "bbc176d567b1c4f68b91f1362fb24f3f607104a494f431d99427c2d819551f5a"),
    SDK + ".zip": ("https://codeload.github.com/crosire/reshade/zip/refs/tags/v6.9.1",
                   "f10a71966f6f0aa2d1e77c2deb575fdc43514a3e83bd238265353a907853b5fb"),
}


def cached_file(cache: Path, filename: str, url: str, expected: str) -> Path:
    """Fetch a build input if absent and always check the pinned digest."""
    target = cache / filename
    if not target.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(16 << 20)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected download: {filename}")
        target.write_bytes(data)
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected cached file: {filename}")
    return target


def dependencies(cache: Path, *, include_installer: bool = True) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for filename, (url, expected) in ASSETS.items():
        if filename == INSTALLER and not include_installer:
            continue
        cached_file(cache, filename, url, expected)
    with zipfile.ZipFile(cache / (SDK + ".zip")) as sdk:
        for file in sdk.namelist():
            if file.startswith(SDK + "/include/") or file == SDK + "/LICENSE.md":
                sdk.extract(file, cache)


def native(cache: Path, dest: Path, smoke: bool) -> None:
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.check_output([
        vswhere, "-latest", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
    ], text=True, timeout=15).strip()
    vcvars = Path(vs) / "VC/Auxiliary/Build/vcvarsall.bat"
    if not vcvars.is_file():
        raise RuntimeError("Install MSVC x86/x64 build tools with the Windows SDK.")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([SRC / "native/build.cmd", vcvars, cache / SDK / "include",
                    "smoke" if smoke else "release"], check=True, cwd=dest, timeout=120)


def build(cache: Path, *, dist: Path = OUT, include_installer: bool = True) -> Path:
    if sys.platform != "win32" or sys.maxsize <= 2**32 or sys.version_info[:2] != (3, 13):
        raise RuntimeError("Build with Windows x64 Python 3.13")
    # PyInstaller --noconfirm removes an existing onedir tree, including
    # recordings created after installation. Never rebuild over that tree.
    if os.path.lexists(dist / "IsaacVision" / "data"):
        raise RuntimeError("This bundle contains a data folder. Build separately with -m capture.release.")
    dependencies(cache, include_installer=include_installer)
    native(cache, cache / "release", False)
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed",
        "--name", "IsaacVision", "--paths", str(ROOT), "--distpath", str(dist),
        "--workpath", str(cache / "pyinstaller"), "--specpath", str(cache),
        "--collect-all", "av", "--exclude-module", "PIL",
        "--log-level", "WARN", str(SRC / "app.py"),
    ], cwd=ROOT, check=True, timeout=600)
    bundle = dist / "IsaacVision"
    payload = bundle / "payload"
    payload.mkdir(exist_ok=True)
    if include_installer:
        shutil.copy2(cache / INSTALLER, payload)
    for file in (cache / "release/IsaacVision.addon32", SRC / "ReShade.ini"):
        shutil.copy2(file, payload)
    mod = payload / "isaacvision_observer"
    mod.mkdir(exist_ok=True)
    for name in ("main.lua", "metadata.xml"):
        shutil.copy2(SRC / "mod" / mod.name / name, mod)
    shutil.copy2(cache / SDK / "LICENSE.md", payload / "ReShade-LICENSE.md")
    licenses = bundle / "licenses"
    licenses.mkdir(exist_ok=True)
    for package in ("av", "numpy", "zstandard", "xxhash", "pyinstaller"):
        package_dist = distribution(package)
        for file in package_dist.files or []:
            if "licenses" in file.parts:
                relative = Path(*file.parts[file.parts.index("licenses") + 1:])
                target = licenses / package / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(package_dist.locate_file(file), target)
    shutil.copy2(Path(sys.base_prefix) / "LICENSE.txt", licenses / "Python.txt")
    for file in Path(sys.base_prefix).glob("tcl/*/license.terms"):
        shutil.copy2(file, licenses / (file.parent.name + ".txt"))
    if include_installer:
        shutil.copy2(SRC / "README.md", bundle / "使用说明.md")
    else:
        guide = SRC / "先读我.txt"
        (bundle / guide.name).write_text(guide.read_text("utf-8-sig"), "utf-8-sig", newline="\r\n")
        shutil.copy2(SRC / "THIRD-PARTY.txt", licenses)
    print(bundle / "IsaacVision.exe")
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "opencode/ivcapture-build")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    if args.native_only:
        dependencies(args.cache)
        native(args.cache, args.cache / "release", False)
    else:
        build(args.cache)
