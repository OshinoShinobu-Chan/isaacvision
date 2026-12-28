"""Isolated, unmodified bed sprites in the measured three-door start room.

The stack identifies a rendering to test. The complete sprite must survive
lighting and composition, and removing that sprite must restore the empty
control. A stack, subtype or bounding rectangle alone never assigns a type.
"""

from dataclasses import dataclass

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import tight_box

from ..capture.graphics import records
from ..io import canonical, digest
from ..replay.draw_templates import draw_signatures
from ..replay.validation import (
    checked_spans,
    effect_mask,
    isolated_effect,
    matches_json,
)

BODY = "d11-t0-n2"
SHEETS = ("gfx/items/pick ups/isaacbed.png", "gfx/grid/props_momsroom.png")
_EMPTY = "b41a6808b76d1ab400c284be82640bc3c75f619209f99d6a085eb77334845718"


@dataclass(frozen=True, slots=True)
class _Form:
    key: str
    subtype: int
    sprite: str
    sheet: str
    upload: tuple[int, int, str]
    materials: str
    size: tuple[int, int]
    pivot: tuple[int, int]
    extent: tuple[int, int, int, int]


_ISAAC = _Form(
    "bed-isaac", 0, "gfx/005.380_Bed.anm2", SHEETS[0],
    (64, 128, "fd3d6e2e40613c24805b62fff0a6957b54a08947cbb18374c26baf9829ae4c52"),
    "3649d349a5a4c35baf93f9a3629f8b77b2f09b00677e648a9b851cc33c34969b",
    (64, 96), (32, 42), (-50, -74, 54, 82))
_MOM = _Form(
    "bed-mom", 10, "gfx/005.380.10_Moms Bed.anm2", SHEETS[1],
    (512, 256, "f86b7c0d4ff067cef89028c6ded0bb68a4f9648801882e72577c23696e743137"),
    "0db66d964b46c243ae3f3b3dfd8976b802ea1ec42e3627caa5ca415e86a8a57a",
    (96, 144), (48, 72), (-78, -124, 86, 112))


@dataclass(frozen=True, slots=True)
class _Pose:
    form: _Form
    anchor: tuple[int, int]
    position: tuple[float, float]
    colors: str

    @property
    def box(self):
        return tuple(a + delta for a, delta in zip(self.anchor * 2, self.form.extent, strict=True))


# All 26 ordered draws, including the full UV, sampler, depth, lighting and
# HUD evidence. The per-pose RGB digest covers only the ablated support.
_STACKS = {
    "8533648b23a8c3df1f47c1850842bfd8fd6ed06560209ed40c556c8b2f867a64": _Pose(
        _ISAAC, (263, 357), (194., 370.), "446dcf9db673e6bd6f1753b28cb00dd98576d47cbbc7d9c107ab86a7365315eb"),
    "5becc1b776eb1226eecdc52663265fda6deedf862d29c405a6e942165e712a33": _Pose(
        _MOM, (263, 357), (194., 370.), "d857771cc415476c8326e94242b7d899e35e372dff4048ff923aa16cbb2a742d"),
    "902db3adfc89b24b41c12eb4cd170bc29c0cd6a8bb6a1e3e22146f4388a7a0ec": _Pose(
        _ISAAC, (259, 357), (191., 370.), "756effe721508ee7b0d2f3b78a971bf21a75e7cf5d2378dfd360f4a955e94844"),
    "7ae49036564ee9f1f7fe650c6220f62ca8360afe62e1597dce92cfb31323b4f9": _Pose(
        _MOM, (259, 357), (191., 370.), "49df7a7bc663baca4cfe0bc3b64f5170023967e8f3c587cef1c88cead4e6dd21"),
    "fe11e0e248efff04015248f5fe7c5990168dafa0333322c3a7f0d6d82cc84019": _Pose(
        _ISAAC, (267, 358), (197., 371.), "f0d94ca57a9d039b88810372453a1d007b4d29f7ce93aaff88891332465d187f"),
    "643ac9abcea8374207c0e7c0c787bbbbbcd8433c7f3c05126c10e11f6beb2ea0": _Pose(
        _MOM, (267, 358), (197., 371.), "7ef1542e82825936d0b5f782f57243c59db6afd58793520830cb6106a395d53f"),
    "d21dc6198ae130370951a773bce06ff2c6f7d7da25e7d607d67d43f53345822d": _Pose(
        _ISAAC, (609, 325), (460., 345.), "cc78a13ffe630e2e1888a274daa9f246d713965bffc750fd84ab0acadd50fc7a"),
    "e12ab06adba03d3b458b276d108fd7aaa6b56c5b1a8ca216d988896eb6fe68d5": _Pose(
        _ISAAC, (271, 331), (200., 350.), "6d3458c159d9cb133ea70d30434ca0a430484491d66f3edea9585f057770c358"),
}


def supported(box, key=None):
    """Veto a projection inconsistent with the calibration, without selecting a label."""
    return (type(box) is tuple and len(box) == 4 and all(type(e) is int for e in box)
            and any(p.box == box and (key is None or p.form.key == key) for p in _STACKS.values()))


def stack(trace, draws):
    """Return the screen calibration or None, never infer a pose from a shared texture."""
    try:
        if len(draws) == 26:
            sampler = draws[11]["samplers"].get("0", {})
            if sampler.get("rgba_sha256") in (_ISAAC.upload[2], _MOM.upload[2]):
                pose = _STACKS.get(digest(canonical(draw_signatures(trace, draws))))
                if pose is not None and matches_json(
                        [sampler[k] for k in ("width", "height", "rgba_sha256")], list(pose.form.upload)):
                    return pose
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ReplayError("AL-SCR-01", "invalid furniture stack") from exc
    return None


def check_owner(groups):
    """Only a unique, separately addressable source may own draw 11."""
    owners = []
    for group in groups:
        spans = checked_spans(group, "furniture")
        if group["source"] == 2 or group["id"] == "entity-2" or any(n == 11 for n, _, _ in spans):
            owners.append((group["id"], group["source"], spans))
    if owners != [("entity-2", 2, ((11, 0, 2),))]:
        raise ReplayError("AL-ENU-01", "unverified furniture owner")


def match(trace, snapshot, materials):
    """Verify every material and owner against one of the measured compositions."""
    pose = stack(trace, snapshot["draws"])
    if (pose is None or type(materials.get("draws")) is not list
            or digest(canonical(materials["draws"])) != pose.form.materials):
        raise ReplayError("AL-SCR-01", "unverified furniture stack")
    check_owner(snapshot.get("draw_groups", ()))
    return pose


def _source(trace, snapshot, obs, pose, lookup, uploads):
    actor = isolated_effect(trace, snapshot, obs)
    form = pose.form
    x, y = pose.anchor
    # The left-side observations retain a fractional offset that is snapped
    # away by the recorded sprite vertices. Check the two independently.
    expected = {
        "source": 2, "type": 5, "variant": 380, "subtype": form.subtype, "sprite": form.sprite,
        "layers": 1, "animation": "Idle", "animation_frame": 0, "visible": True, "frame": 16,
        "overlay_animation": "", "overlay_frame": -1, "vx": 0., "vy": 0.,
        "x": pose.position[0], "y": pose.position[1],
        "screen_x": x / 2 + (0.00001525879 if x < 427 else 0.), "screen_y": y / 2,
    }
    layers = lookup(form.sprite, "Idle", 0)
    if (not matches_json({k: actor.get(k) for k in expected}, expected)
            or layers.get("status") != "candidate" or not matches_json(
                layers.get("layers"), [{"sheet": form.sheet, "crop": [0, 0, *form.size]}])
            or uploads.get(form.upload) != [form.sheet]):
        raise ReplayError("AL-ENU-01", "unverified furniture source or layer")


def _support(trace, snapshot, pose):
    """Project the actual nonzero alpha, including the sprite's translucent edge."""
    uid = snapshot["draws"][11]["samplers"]["0"]["texture"]
    width, height, checksum = pose.form.upload
    payload = [data[-1] for kind, data in records(trace) if kind == "texture" and data[0] == uid]
    if len(payload) != 1 or not payload[0] or digest(payload[0]) != checksum:
        raise ReplayError("AL-RPL-03", "missing furniture pixels")
    w, h = pose.form.size
    alpha = np.frombuffer(payload[0], np.uint8).reshape(height, width, 4)[:h, :w, 3]
    ys, xs = np.nonzero((alpha != 0).repeat(2, axis=0).repeat(2, axis=1))
    xs += pose.anchor[0] - 2 * pose.form.pivot[0]
    ys += pose.anchor[1] - 2 * pose.form.pivot[1]
    if not ((xs >= 0) & (xs < 854) & (ys >= 0) & (ys < 480)).all():
        raise ReplayError("AL-RPL-03", "clipped furniture support")
    support = np.zeros((480, 854), bool)
    support[ys, xs] = True
    return support


def measure(trace, snapshot, materials, obs, lookup, uploads, replay):
    """Verify the visible body and empty control before narrowing the shadow scan."""
    pose = match(trace, snapshot, materials)
    _source(trace, snapshot, obs, pose, lookup, uploads)
    body = effect_mask(replay.ablate_primitives(BODY), "furniture")
    if not np.array_equal(body, effect_mask(replay.ablate("entity-2"), "furniture")):
        raise ReplayError("AL-RPL-02", "furniture group differs from its primitive")
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    if (not np.array_equal(body, _support(trace, snapshot, pose)) or tight_box(body) != pose.box
            or digest(rgb[body].tobytes()) != pose.colors):
        raise ReplayError("AL-RPL-03", "incomplete visible furniture")
    bare = replay.without_primitives_rgb(BODY)
    if (digest(bare) != _EMPTY
            or not np.array_equal(body, np.any(np.frombuffer(bare, np.uint8).reshape(rgb.shape) != rgb, axis=2))):
        raise ReplayError("AL-RPL-02", "furniture removal did not restore the empty room")
    return tight_box(body)
