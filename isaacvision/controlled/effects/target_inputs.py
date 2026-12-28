"""Compare isolated reticles on the actual D crop, including nearby pixels.

The measured layouts have one 32×32 nearest-filtered, clamp-to-edge quad.
Replace its complete upload, leaving the separate light, tint, geometry and
every later draw untouched. This inventory covers same-size whole uploads
only; it cannot authorize lines, atlas fragments or other compositions.
"""

from io import BytesIO

from PIL import Image

from isaacvision.dataset.index import crop_input_bytes
from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import WorldCropPolicy, world_crop_index

from ..io import canonical, digest, read
from ..replay.ownership import spans
from ..replay.validation import matches_json
from ..visual import assets
from . import effect_volleys, target_templates

TASK = "TG-D-INDICATOR"
EXPERT = "TG-8F-INDICATOR"
SUBJECT = "indicator-0"
POLICY = WorldCropPolicy("indicator-probe-v1", (8,) * 4, (128, 128))
_CATALOG = "126aa0a684b727a01d8b1e25d5d725ef2703a08dc4c978aa563de165902cced0"
_UPLOADS = "75632e6477cf1638e2c8109bee3b51246581560de5b9b180672be1be1d5f7124"
_BODIES = {12: target_templates.BODY, 13: "d13-t0-n2"}


def load_uploads(game, visual):
    """Rebuild the 988 path bindings and coalesce only byte-identical uploads."""
    textures = {k: v for k, v in visual["textures"].items() if v["upload_size"] == [32, 32]}
    if len(textures) != 988 or digest(canonical(textures)) != _CATALOG:
        raise ValueError("incomplete reticle upload catalog")
    extra = assets.supplements(game)
    pool = {}
    for item in textures.values():
        rel = item["path"]
        data = read(extra.get(rel, game / rel), 1 << 20)
        if digest(data) != item["sha256"]:
            raise ValueError("changed reticle comparison file")
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if list(image.size) != item["size"]:
                raise ValueError("unexpected reticle comparison dimensions")
            rgba = assets.padded_texture(image.convert("RGBA").convert("RGBa")).tobytes()
        key = item["upload_sha256"]
        if digest(rgba) != key or pool.setdefault(key, rgba) != rgba:
            raise ValueError("changed reticle comparison upload")
    return dict(sorted(pool.items()))


def _complete(keys):
    return len(keys) == 983 and digest(canonical(keys)) == _UPLOADS


def _indicator_volley(trace, draws):
    """Require a complete calibrated mixed stack whose volley belongs to indicator."""
    if not trace:
        return False
    try:
        volley = effect_volleys.find(trace, draws)
        return volley is not None and volley.lane == "indicator"
    except (ReplayError, AttributeError, KeyError, TypeError, ValueError, OSError):
        return False


def _target(trace, draws):
    if type(draws) is not list:
        return None
    if len(draws) == 27:
        draw, key = 12, target_templates.body_upload(draws)
    elif len(draws) == 28:
        if not _indicator_volley(trace, draws):
            return None
        draw, key = 13, target_templates.body_upload(draws, draw=13)
    else:
        return None
    return None if key is None else (draw, key)


def edits(draws, groups, pool, *, trace=None):
    """Declare edits only for a whole, individually addressed target upload."""
    if pool is None:
        return {}
    target = _target(trace, draws)
    if target is None:
        return {}
    draw, key = target
    owners = [g for g in groups if g["id"] == "entity-2" or g["source"] == 2
              or any(d == draw for d, _, _ in spans(g))]
    if len(owners) != 1:
        return {}
    owner, = owners
    if (owner["id"] != "entity-2" or not matches_json(owner["source"], 2)
            or not matches_json([list(s) for s in spans(owner)], [[draw, 0, 2]])):
        return {}
    keys = tuple(pool)
    if (not _complete(keys) or key not in pool
            or any(type(v) is not bytes or len(v) != 4096 or digest(v) != k for k, v in pool.items())):
        raise ReplayError("AL-RPL-04", "incomplete reticle comparison uploads")
    return {draw: {"keys": keys, "draws": (draw,)}}


def crop(uid, box):
    """Use the same fixed B rectangle and canvas for every comparison."""
    return world_crop_index(uid, SUBJECT, "indicator", box, POLICY)


def compare(evidence, replay, box):
    """Require the original upload alone to reproduce the complete D input."""
    draws = evidence.snapshot["draws"]
    trace = None
    if type(draws) is list and len(draws) == 28:
        from ..replay.backend import replay_stream
        trace = replay_stream(evidence)
    target = _target(trace, draws)
    if target is None:
        raise ReplayError("AL-RPL-04", "unverified reticle upload or stack")
    draw, expected = target
    body = _BODIES[draw]
    primitives = [(g.id, p) for g in replay.inventory for p in g.primitives
                  if g.id == "entity-2" or p.source_id == "entity-2" or p.id == body]
    if (len(primitives) != 1 or primitives[0][0] != "entity-2"
            or primitives[0][1].source_id != "entity-2" or primitives[0][1].id != body
            or not _complete(primitives[0][1].replacements)):
        raise ReplayError("AL-RPL-04", "unverified reticle replacement inventory")
    spec = crop(evidence.row["frame_uid"], box)
    matches = replay.matching_candidates(body, SUBJECT, lambda rgb: crop_input_bytes(rgb, spec, expected=spec))
    if matches != (expected,):
        raise ReplayError("AL-IND-01", "ambiguous or contradictory reticle input")
