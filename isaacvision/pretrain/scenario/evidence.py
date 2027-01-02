"""Optional, bounded native images for local development review."""

from collections.abc import Callable
from hashlib import blake2b
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from isaacvision.config.paths import checked_path, open_regular

from ..observation.check_hud import read_hud
from ..observation.verify import visual_start
from ..runtime.artifacts import canonical

_MAX_PNG = 2 << 20


def frame_writer(directory: Path, *, budget_bytes: int) -> Callable[[str, np.ndarray], None]:
    """Give one development worker an exclusive share of the PNG budget."""
    directory = checked_path(directory)

    def write(stem: str, rgb: np.ndarray) -> None:
        nonlocal budget_bytes
        with BytesIO() as buffer:
            Image.fromarray(rgb).save(buffer, format="PNG", compress_level=1)
            size = buffer.tell()
            if size > min(_MAX_PNG, budget_bytes):
                raise ValueError("development PNG budget exhausted")
            with (directory / f"{stem}.png").open("xb") as stream:
                stream.write(buffer.getbuffer())
            budget_bytes -= size

    return write


def verify_frame(path: Path, record: dict, *, geometry: bool) -> None:
    """Recompute the HUD and visible anchors of an independently admitted draw."""
    try:
        with open_regular(checked_path(path)) as (stream, info):
            if info.st_size > _MAX_PNG:
                raise ValueError("oversized RGB evidence")
            with Image.open(stream, formats=("PNG",)) as image:
                png = cast(PngImageFile, image)
                if png.size != (854, 480) or png.mode != "RGB" or png.n_frames != 1:
                    raise ValueError("invalid retained RGB format")
                rgb = np.asarray(png)
    except OSError as exc:
        raise ValueError("damaged RGB evidence") from exc
    if blake2b(rgb, digest_size=16).hexdigest() != record["rgb"]:
        raise ValueError("retained RGB does not match the recorded observation")
    hud = read_hud(rgb)
    if canonical(hud) != canonical(record["hud"]) or canonical(
        visual_start(rgb, hud) if geometry else {}
    ) != canonical(record["pixels"]):
        raise ValueError("retained RGB disagrees with HUD or visual anchors")
