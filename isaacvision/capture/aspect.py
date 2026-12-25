"""Geometry policy for new recordings; old archives remain readable."""

WINDOW_SIZES: dict[str, tuple[int, int] | None] = {
    "keep": None,
    "854x480": (854, 480),
    "1281x720": (1281, 720),
    "1708x960": (1708, 960),
    "1920x1080": (1920, 1080),
    "2135x1200": (2135, 1200),
    "2304x1296": (2304, 1296),
    "2400x1350": (2400, 1350),
}


def matches_aspect(width: int, height: int) -> bool:
    """Allow 0.1% relative error around 16:9, including the 427:240 HUD grid.

    Keep the integer comparison in sync with the pre-readback gate in addon.cpp.
    This checks geometry alone, not pixel limits or HUD calibration.
    """
    return (type(width) is int and type(height) is int and width > 0 and height > 0
            and abs(9 * width - 16 * height) * 1000 <= 16 * height)
