"""Keep collected data beside the running application, independent of its cwd."""

from pathlib import Path
import tempfile


def data_root(bundle: Path) -> Path:
    """Locate this copy's data folder without creating or migrating anything."""
    root = bundle.resolve() / "data"
    for folder in (root, root / "runs"):
        if folder.is_symlink() or folder.is_junction():
            raise ValueError(f"数据目录不能是链接或目录联接：{folder}")
        if folder.exists() and not folder.is_dir():
            raise ValueError(f"数据目录被同名文件占用：{folder}")
    return root


def prepare_data(bundle: Path) -> Path:
    """Check both status and recording locations before enabling capture."""
    root = data_root(bundle)
    try:
        for folder in (root, root / "runs"):
            folder.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=folder, prefix=".iv-write-") as probe:
                probe.write(b"1")
                probe.flush()
    except OSError as exc:
        raise OSError(f"无法写入 {root}。请确认程序所在目录的写入权限和磁盘空间。") from exc
    return root
