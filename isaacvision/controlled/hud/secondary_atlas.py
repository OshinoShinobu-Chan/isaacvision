"""Exclude non-hourglass special secondary atlases from a verified crop.

The fixed manifest covers 246 physical 32x32 blocks, including padding and
negative controls, from 15 v1.7.9b active icon atlases for items
290, 326, 352, 434, 474, 479, 483, 489, 523, 640 (regular and belial),
685, 710, 711, and 720.  Duplicate pixel blocks stay as separate keys.
The caller combines these controls with 721 collectible icons and 16
hourglass 422 tiles for 983 joint secondary-slot comparisons.

Notes:
    Item 715 Hold is excluded from this 32x32 manifest: its extra layer is the
    separate ``ui_poops.png`` IdleSmall 16x16 animation, not a 32x32 block.
    The three book overlays (584, 34, 59) are primary-slot-only and are not
    secondary candidates.  Four source PNGs (326, 483, 640-belial, 710) are
    absent from the named resource trees on the test host. These are
    resolved by ``assets.supplements`` and pinned in the capture manifest.

    ``exclude_controls`` uses opaque RGB contradictions only.  Fully
    transparent blank blocks have no pixels of their own and are treated as
    already excluded by the caller's verified non-empty independent joint
    ablation evidence for the actual secondary draw.  A non-empty
    semi-transparent block without any opaque texel has no such independent
    exclusion basis and is rejected.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH, native_hud_box

from ..io import canonical, digest, read
from ..visual.assets import supplements

__all__ = ["exclude_controls", "load_controls", "validate_controls"]

_RULE = "AL-HUD-02"
_TILE_SIDE = 32
_TILE_BYTES = _TILE_SIDE * _TILE_SIDE * 4
_RGB_BYTES = FRAME_WIDTH * FRAME_HEIGHT * 3
_MAX_PNG = 8 << 20
_FACE = (30, 24, 62, 56)

# (item id, slug, canonical game-relative path, (width, height), PNG sha256,
#  premultiplied RGBA sha256, 32x32 tile count)
_ATLASES = (
    (290, "costume_rebirth_90_thejar",
     "resources/gfx/characters/costumes/costume_rebirth_90_thejar.png",
     (352, 32),
     "e7cbe111750c64bf3d2041877ced2f9c7321e8e4b4171395e7685848536405e0",
     "dc0cb216b708fa0c457e2cec879cbdbf9a2f082416350bb528d565d00a25b040", 11),
    (326, "hud_breathoflife", "resources-dlc3/gfx/ui/hud_breathoflife.png",
     (64, 32),
     "30c6c88e68d9263a0567cdc5ad68d0646ddb19bf148d0ec09795facd9c148d99",
     "b37f1a81bcd27a16778d63f008f6cf303d0e3bed8affda771e184572bfb0bb6e", 2),
    (352, "hud_glasscannon", "resources/gfx/ui/hud_glasscannon.png",
     (64, 32),
     "e4c08d114bd36915b4fd5db55311537346f66286a34ba41d135a4b55435bb878",
     "e1e07b7670a420bc06c647481ec286406ceaad7b3ee73beb23a92822875d3277", 2),
    (434, "costume_434_jarofflies",
     "resources/gfx/characters/costumes/costume_434_jarofflies.png",
     (352, 64),
     "47ca3987855567e48b85efbd5526f33a22488bdf6812ab8840d43a7df00c787c",
     "ed00c2d36da9804732cea05ed214b4bb04a1223cbb7b1fb06f5123f4258e7b5d", 22),
    (474, "hud_brokenglasscannon", "resources/gfx/ui/hud_brokenglasscannon.png",
     (64, 32),
     "d72642bb605ef54511d0da0a1b18e8c6a1920fd9b883d167b3540e82e5652ff3",
     "23000630de2812f99b335e7485e44ed20b1846031ba5af6654822642137ac1df", 2),
    (479, "hud_smelter", "resources/gfx/ui/hud_smelter.png",
     (64, 32),
     "b2f99fb00cd3cb013efa030046f9c1e962dd9a37b3cf2651bf9570364a1f04af",
     "eed61402818bac0d75d20ad928de60825d57f701989a1f6e4542ebf383f8c69f", 2),
    (483, "hud_mamamega", "resources/gfx/ui/hud_mamamega.png",
     (64, 32),
     "5e5a82707a46abc643534fa80a9080b98caefc73d1d9a9a9389b7ee882932227",
     "11d9475424c6d8b58b2476b9c717f808d2fd141eb5307ef8d2473b6ef5a7ab02", 2),
    (489, "costume_489_dinfinity",
     "resources/gfx/characters/costumes/costume_489_dinfinity.png",
     (512, 32),
     "0172b4a8dc605422df5c54129c00f8a2887ef494707eced80250bac0ffd2404e",
     "fd1065a6092420c71331dc66372d1c1630bbd83d9e5e08e84c471d9660f17a1c", 16),
    (523, "costume_523_movingbox",
     "resources/gfx/characters/costumes/costume_523_movingbox.png",
     (64, 32),
     "d144fccdbb1165d457d0756ed316f392b2c741eb9a1ecd54c206ea70287400f9",
     "f8cb513126623fb1265dde2f33d7fbff2148f65a0a9dd8b224cc3f5c605f0d40", 2),
    (640, "hud_urnofsouls", "resources-dlc3/gfx/ui/hud_urnofsouls.png",
     (1024, 64),
     "44d2e48d0b2acfb126bdfb62d905a4a06a7d20b9232232ff480d9a0e9891b5dd",
     "6aee4fc66ccad20335d1f832fb56894ec31bd010617a3df53c36b941a95d8e6f", 64),
    (640, "hud_urnofsouls_belial",
     "resources-dlc3/gfx/ui/hud_urnofsouls_belial.png",
     (1024, 64),
     "2f65e030cecb4312dcce77f370249dd37a9e12cd259084312a3bb92f75f396b2",
     "89406461be24309ca9c882820241338eabf12568fbcb700d5fd6e440e7ac1d33", 64),
    (685, "hud_jarofwisps", "resources-dlc3/gfx/ui/hud_jarofwisps.png",
     (512, 64),
     "40a6acdbd7620a647902f1bd5eb65011f99e9a92853e5f375a6d0022f3bf4c4d",
     "d6d4235b5e871ad7eb92066711422a0eb0995b2a999df476443dda0b3cc3efed", 32),
    (710, "hud_bagofcrafting", "resources-dlc3/gfx/ui/hud_bagofcrafting.png",
     (288, 32),
     "f55d5806f95f9b1ab8c133dec6d289a458786982bc6bde4d17a69c05ee1411f6",
     "6fde00c723dd5504d1cc6ad508a01176cd25d0b2c02a99670d106d9fb31990ad", 9),
    (711, "hud_flip", "resources-dlc3/gfx/ui/hud_flip.png",
     (64, 32),
     "1b5a96257a5082bee59e7bbbdf871bb457ecb959d991f11823d4580369f4a573",
     "5ad158a322cb48b9c8cf0a4dd21e3d662c65764077788dc1a860ddc8cacb8b76", 2),
    (720, "hud_everythingjar", "resources-dlc3/gfx/ui/hud_everythingjar.png",
     (448, 32),
     "4741a2900ee359ebd8f6530e73b72fc038a4c5600b35f1ba1f5b77d2272e468b",
     "68a92513e8f5c0a8bc382c44e038ae5d5d4c67998047b663c46b4c8d28c8879d", 14),
)
_TILE_COUNT = 246
_MANIFEST_KEYS = tuple(
    f"control-{item}-{slug}-r{row}c{col}"
    for item, slug, _path, (width, height), _raw, _rgba, _count in _ATLASES
    for row in range(height // _TILE_SIDE)
    for col in range(width // _TILE_SIDE)
)
_CONTROLS_SHA256 = "2c92f9a148423f5438486a2c32522cc0ff1fefb74b89da6ccf0feac08da58859"


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ReplayError(_RULE, reason)


def _controls_digest(controls: dict[str, bytes]) -> str:
    return digest(canonical([[key, digest(controls[key])] for key in sorted(controls)]))


def validate_controls(controls: object) -> dict[str, bytes]:
    """Verify the complete sealed key-to-texel mapping before registering edits."""
    _require(type(controls) is dict, "invalid control inventory type")
    _require(len(controls) == _TILE_COUNT, "incomplete control inventory")
    _require(all(type(key) is str for key in controls), "invalid control key")
    _require(set(controls) == set(_MANIFEST_KEYS), "control inventory keys differ from manifest")
    for key in _MANIFEST_KEYS:
        value = controls[key]
        _require(type(value) is bytes and len(value) == _TILE_BYTES,
                 f"invalid control tile structure: {key}")
        texels = np.frombuffer(value, dtype=np.uint8).reshape(_TILE_SIDE, _TILE_SIDE, 4)
        _require(not np.any(texels[:, :, :3] > texels[:, :, 3:4]),
                 f"non-premultiplied control tile: {key}")
    _require(_controls_digest(controls) == _CONTROLS_SHA256,
             "control inventory digest mismatch")
    return controls


def load_controls(game: Path) -> dict[str, bytes]:
    """Load and verify every fixed non-hourglass special secondary atlas block.

    Args:
        game: Local v1.7.9b game root containing ``resources`` and
            ``resources-dlc3`` trees.

    Returns:
        A deterministic 246-entry mapping of fixed keys to 32x32 premultiplied
        RGBA8 tile bytes (4096 bytes each), retaining duplicate pixel blocks.

    Raises:
        ReplayError: The game path, resource lookup, PNG bytes, dimensions or
            premultiplied texel digests fail the fixed manifest verification.

    Notes:
        Keep this inventory separate from the ordinary item dictionary.
        It is only applicable to the measured secondary comparison.
        Fully transparent blank blocks remain in the returned inventory and
        rely on the caller's non-empty joint-ablation precondition.
    """
    _require(isinstance(game, Path), "invalid game path")
    try:
        extra = supplements(game)
    except (OSError, ValueError) as exc:
        raise ReplayError(_RULE, "invalid local game supplements") from exc
    _require(type(extra) is dict, "invalid local game supplements")

    controls: dict[str, bytes] = {}
    for item, slug, rel, size, raw_sha, rgba_sha, count in _ATLASES:
        width, height = size
        _require(width % _TILE_SIDE == 0 and height % _TILE_SIDE == 0,
                 f"invalid control atlas dimensions: {rel}")
        _require((width // _TILE_SIDE) * (height // _TILE_SIDE) == count,
                 f"invalid control tile count: {rel}")
        path = extra.get(rel, game / rel)
        try:
            raw = read(path, _MAX_PNG)
        except (OSError, ValueError) as exc:
            raise ReplayError(_RULE, f"unreadable control atlas: {rel}") from exc
        _require(digest(raw) == raw_sha, f"control atlas PNG digest mismatch: {rel}")
        try:
            with Image.open(BytesIO(raw), formats=["PNG"]) as image:
                _require(image.size == (width, height),
                         f"control atlas size mismatch: {rel}")
                rgba = image.convert("RGBA").convert("RGBa")
                data = rgba.tobytes()
        except ReplayError:
            raise
        except (OSError, ValueError) as exc:
            raise ReplayError(_RULE, f"invalid control atlas PNG: {rel}") from exc
        _require(len(data) == width * height * 4 and digest(data) == rgba_sha,
                 f"control atlas RGBA digest mismatch: {rel}")
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
        _require(not np.any(pixels[:, :, :3] > pixels[:, :, 3:4]),
                 f"non-premultiplied control atlas: {rel}")
        for row in range(height // _TILE_SIDE):
            for col in range(width // _TILE_SIDE):
                key = f"control-{item}-{slug}-r{row}c{col}"
                tile = pixels[row * _TILE_SIDE:(row + 1) * _TILE_SIDE,
                              col * _TILE_SIDE:(col + 1) * _TILE_SIDE]
                _require(key not in controls, f"duplicate control key: {key}")
                controls[key] = np.ascontiguousarray(tile).tobytes()
    _require(set(controls) == set(_MANIFEST_KEYS), "control key generation mismatch")
    return validate_controls(controls)


def exclude_controls(controls: dict[str, bytes], rgb: bytes) -> None:
    """Prove every control block impossible for the verified secondary crop.

    Args:
        controls: Exact mapping returned by :func:`load_controls`.
        rgb: Actual 854x480 RGB8 frame bytes (1,229,760 bytes) from the
            verified unoccluded, untinted secondary slot presentation.

    Returns:
        ``None`` when every non-blank control has at least one opaque texel in
        the measured crop whose RGB differs from the actual input.

    Raises:
        ReplayError: The control structure/digest is invalid, ``rgb`` is
            malformed, a non-empty semi-transparent block has no opaque
            exclusion support, a control has no opaque pixel inside the
            measured crop, or a control's opaque pixels match the actual input
            (same actual pixels), so exclusion cannot be proved.

    Notes:
        The foreground box is [30,24,62,56] and the measured crop is
        [12,16,60,66]; only opaque texels whose mapped frame coordinate lies in
        both are evidence.  Fully transparent blank blocks are skipped because
        the caller has already verified the actual draw through a non-empty
        independent joint ablation; this function never claims to disprove a
        blank block from RGB alone.
    """
    inventory = validate_controls(controls)
    _require(type(rgb) is bytes and len(rgb) == _RGB_BYTES,
             "invalid 854x480 RGB8 input")
    image = np.frombuffer(rgb, dtype=np.uint8).reshape(FRAME_HEIGHT, FRAME_WIDTH, 3)
    crop = native_hud_box(FRAME_WIDTH, FRAME_HEIGHT, "active_items_top_left", "active_secondary")
    left = max(_FACE[0], crop[0])
    top = max(_FACE[1], crop[1])
    right = min(_FACE[2], crop[2])
    bottom = min(_FACE[3], crop[3])
    _require(left < right and top < bottom, "empty measured secondary evidence region")
    observed = image[top:bottom, left:right]

    for key in _MANIFEST_KEYS:
        tile = np.frombuffer(inventory[key], dtype=np.uint8).reshape(
            _TILE_SIDE, _TILE_SIDE, 4)
        alpha = tile[:, :, 3]
        if not alpha.any():
            # Fully transparent blank: excluded by the caller's verified
            # non-empty independent joint ablation, not by RGB evidence here.
            continue
        opaque = alpha == 255
        _require(bool(opaque.any()),
                 f"unprovable non-opaque semi-transparent control: {key}")
        tile_left = left - _FACE[0]
        tile_top = top - _FACE[1]
        tile_right = right - _FACE[0]
        tile_bottom = bottom - _FACE[1]
        evidence = opaque[tile_top:tile_bottom, tile_left:tile_right]
        _require(bool(evidence.any()),
                 f"unprovable control without opaque crop evidence: {key}")
        expected = tile[tile_top:tile_bottom, tile_left:tile_right, :3]
        mismatch = np.any(observed[evidence] != expected[evidence], axis=1)
        _require(bool(mismatch.any()),
                 f"control shares actual pixels and cannot be excluded: {key}")
