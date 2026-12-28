"""Measure each passive slot on the crop selected by its visible markers."""

from isaacvision.dataset.views import hud_crop_index

from ..replay.backend import primitive_id


def passive_masks(grid, replay, uid, character):
    """Confirm each marker or icon in its own input crop before naming a layout."""
    unknown = {"status": "unresolved", "visible_grid": None, "slots": []}
    if not grid or type(character) is not int or character != 21:
        return unknown
    layout = grid["visible_grid"]
    slots = []
    selection = grid["selection"]
    for physical, draw, first, count in grid["cells"]:
        crop = hud_crop_index(uid, "passive_items", f"passive_item_{physical}",
                              player_character_id=character, visible_grid=layout)
        x, y, r, b = crop["roi_px"]
        ids = [primitive_id(draw, i, 2) for i in range(first, first + count, 2)]
        _, mask = replay.ablate_primitives(*ids)
        changed = int(mask[y:b, x:r].sum())
        if not changed:
            return unknown
        if count == 4:
            # icon_layers._pair establishes offset shadow, then foreground.
            # The shadow alone cannot prove an occupied slot.
            _, foreground = replay.ablate_primitives(ids[1])
            if not foreground[y:b, x:r].any():
                return unknown
        selected = None
        if selection is not None:
            selected = physical == selection[0]
            if selected:
                _, marker = replay.ablate_primitives(primitive_id(*selection[1:]))
                if not marker[y:b, x:r].any():
                    return unknown
        slots.append({"physical": physical, "slot": crop["selectors"]["display_slot"],
                      "present": count == 4, "selected": selected,
                      "in_crop_rgb": changed, "primitives": ids})
    return {"status": "candidate", "visible_grid": layout, "slots": slots,
            "selection": selection}
