"""Check the final, visible contribution of individual wall strips and shadows."""

from dataclasses import asdict

from isaacvision.dataset.views import frame_norm_box, tight_box

from ..effects.bomb_phases import covered_shadow
from ..effects.shadows import inspect_shadows
from ..io import digest
from ..replay.backend import primitive_id
from .walls import inspect_walls


def geometry(native, mask):
    """Record the actual RGB contribution on both grids, without assigning a class."""
    box = tight_box(mask)
    return {"changed_rgb": int(mask.sum()), "box_px": box,
            "box": None if box is None else asdict(frame_norm_box(box, 854, 480)),
            "native_mask_sha256": digest(native.tobytes()), "mask_sha256": digest(mask.tobytes())}


def measure_layers(proof, key, replay, *, occlusion=None):
    """Require a distinct in-bounds contribution or an independently proven occlusion."""
    if proof["status"] != "candidate":
        return proof
    seen, layers = set(), []
    for item in proof[key]:
        uid = primitive_id(item["draw"], item["first"], 2)
        if uid in seen:
            raise ValueError("repeated surface primitive")
        seen.add(uid)
        native, mask = replay.ablate_primitives(uid)
        visible = geometry(native, mask)
        box = visible["box_px"]
        x, y, r, b = item["box"]
        if not box and key == "shadows" and occlusion is not None and not native.any():
            revealed = occlusion(item)
            if revealed:
                layers.append({**item, "contribution": visible, "revealed_pixels": revealed})
                continue
        if not box or not (x <= box[0] < box[2] <= r and y <= box[1] < box[3] <= b):
            return {"status": "unresolved", "reason": "missing_or_displaced_contribution", key: []}
        layers.append({**item, "contribution": visible})
    if not layers:
        raise ValueError("empty candidate surface")
    return {**proof, key: layers}


def surface_evidence(trace, draws, obs, uploads, floor, materials, replay):
    """Bind projected surfaces to the same frame and independently remove each quad."""
    def occlusion(item):
        return covered_shadow(trace, draws, obs, item, replay)

    return (measure_layers(inspect_walls(trace, draws, floor, materials), "walls", replay),
            measure_layers(inspect_shadows(trace, draws, obs, uploads), "shadows", replay, occlusion=occlusion))
