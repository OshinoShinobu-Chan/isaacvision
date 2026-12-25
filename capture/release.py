"""Create and test a Windows x64 transfer ZIP without using local player data."""

from __future__ import annotations

from datetime import date
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from capture.build import ROOT, build, cached_file
from isaacvision.capture import CAPTURE_VERSION
from isaacvision.capture.selftest import passed


_PAYLOAD = {
    "payload/IsaacVision.addon32",
    "payload/ReShade.ini",
    "payload/ReShade-LICENSE.md",
    "payload/isaacvision_observer/main.lua",
    "payload/isaacvision_observer/metadata.xml",
}
_REQUIRED = _PAYLOAD | {
    "IsaacVision.exe", "先读我.txt", "_internal/python313.dll",
    "_internal/base_library.zip", "licenses/THIRD-PARTY.txt",
}
_NOTICES = {
    "COPYING.LGPLv3": "da7eabb7bafdf7d3ae5e9f223aa5bdc1eece45ac569dc21b3b037520b4464768",
    "COPYING.GPLv2": "8177f97513213526df2cf6184d8ff986c675afb514d4e68a404010521b880643",
    "COPYING.GPLv3": "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903",
    "COPYING.LGPLv2.1": "246041b6ecf9bc32d718a62c57877c78b5eb397b6467e74ed7ae2626ab189c30",
    "Tcl-8.6.txt": "c0a69a2bfd757361ec7e6143973b103c90409316b49e9c88db26ad6388e79f16",
}


def _notices(cache: Path, bundle: Path) -> None:
    for name, digest in _NOTICES.items():
        url = ("https://raw.githubusercontent.com/tcltk/tcl/core-8-6-branch/license.terms"
               if name == "Tcl-8.6.txt" else
               "https://raw.githubusercontent.com/FFmpeg/FFmpeg/master/" + name)
        shutil.copy2(cached_file(cache, name, url, digest), bundle / "licenses")


def _pack(bundle: Path, archive: Path) -> None:
    """Allow only the clean PyInstaller output, test components and notices."""
    files = {}
    for path in bundle.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Unexpected link: {path}")
        if not path.is_file():
            continue
        name = path.relative_to(bundle).as_posix()
        if name not in _REQUIRED and not name.startswith(("_internal/", "licenses/")):
            raise ValueError(f"Unexpected bundle file: {name}")
        if (path.suffix.lower() in {".exe", ".ivc", ".part", ".log", ".pdb"}
                and name != "IsaacVision.exe") or path.name.lower() in {
                    "opengl32.dll", "reshade32.dll", "reshade64.dll", "install.json",
                    "self-test.json", "status.json", "logpath.txt", "worker.txt",
                }:
            raise ValueError(f"Not transferable: {name}")
        files[name] = path
    if missing := _REQUIRED - files.keys():
        raise ValueError(f"Missing files: {sorted(missing)}")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as out:
        for name in sorted(files):
            out.write(files[name], "IsaacVision/" + name)
    print(f"ZIP: {len(files)} files, {archive.stat().st_size:,} bytes")


def _verify(archive: Path, temp: Path) -> None:
    # Only used on the archive freshly produced above. Full extraction also
    # checks the CRC of every entry, including optional runtime dependencies.
    target = temp / "试采 验证"
    with zipfile.ZipFile(archive) as source:
        source.extractall(target)
    folder = target / "IsaacVision"
    profile = temp / "profile"
    profile.mkdir()
    # Do not let the developer's Python or PATH supply missing runtime files.
    system = Path(os.environ["SystemRoot"])
    env = dict(os.environ, LOCALAPPDATA=str(profile), APPDATA=str(profile),
               PATH=os.pathsep.join(map(str, (system / "System32", system))))
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "TCL_LIBRARY", "TK_LIBRARY"):
        env.pop(key, None)
    subprocess.run([folder / "IsaacVision.exe", "--self-test"], cwd=target,
                   env=env, check=True, timeout=60)
    report = json.loads((folder / "self-test.json").read_text("utf-8"))
    if not passed(report):
        raise RuntimeError(f"Extracted bundle failed self-test: {report}")
    if (profile / "IsaacVision/TestCapture").exists() or (folder / "data").exists():
        raise RuntimeError("Self-test unexpectedly created an installation or a data folder")
    print("Extracted test:", report)


def release() -> Path:
    """Stage separately so rebuilding a ZIP cannot replace an installed copy."""
    cache = Path(tempfile.gettempdir()) / "opencode/ivcapture-build"
    cache.mkdir(exist_ok=True, parents=True)
    out = ROOT / "runs/release"
    out.mkdir(exist_ok=True, parents=True)
    name = f"IsaacVision-Capture-{date.today():%Y%m%d}-v{CAPTURE_VERSION}-win-x64-test.zip"
    with tempfile.TemporaryDirectory(prefix="transfer-", dir=cache) as work:
        temp = Path(work)
        bundle = build(cache, dist=temp / "dist", include_installer=False)
        _notices(cache, bundle)
        archive = temp / name
        _pack(bundle, archive)
        _verify(archive, temp)
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        check = temp / (name + ".sha256")
        check.write_text(f"{digest}  {name}\n", "ascii")
        archive.replace(out / name)
        check.replace(out / check.name)
    print(f"{out / name}\nSHA-256: {digest}")
    return out / name


if __name__ == "__main__":
    release()
