"""Packaged GUI / worker entry point."""

import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) == 1:
        from isaacvision.capture.wizard import manage
        return manage(Path(sys.executable).parent)
    if len(sys.argv) == 3 and sys.argv[1] == "--worker" and sys.argv[2].isdecimal():
        from isaacvision.capture.setup import ROOT
        from isaacvision.capture.worker import start
        return start(int(sys.argv[2]), ROOT)
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        from isaacvision.capture.selftest import passed, run
        from isaacvision.capture.setup import INSTALLER_RELATIVE
        bundle = Path(sys.executable).parent
        return int(not passed(run(bundle), external_installer=not (bundle / INSTALLER_RELATIVE).is_file()))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
