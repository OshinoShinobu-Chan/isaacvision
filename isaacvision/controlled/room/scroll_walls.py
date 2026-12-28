"""Measured three-sided wall layouts in a clipped 427×240 logical viewport.

Each control was reproduced on both large-check-43 captures. The two draws
identify the sampled surfaces and projection only. The caller checks every
wall vertex and sampler and measures each strip's actual RGB contribution.
"""

from ..io import canonical, digest
from ..replay.draw_templates import draw_signatures
from ..replay.validation import matches_json
from .floor import inspect_floor

REASON = "scrolling_room_visible_walls"

# (floor stencil in texels, logical origin of the sampled window, digest
# of the ordered floor and wall draw signatures). Both surfaces use the
# same translation. The horizontal narrow room has a 52-texel upper pad.
_CONTROLS = (
    ((52, 52, 390, 416), (44.5, 28.5), "eb13f369923476a53e01d036c6a033134fd2b6698fb1d261a320379430666a8c"),
    ((52, 52, 390, 416), (44.5, -151.), "c8b189b2e1b92258fdd91f80d29a139c9ebdfd12a93d518cf62f597e6ff931b2"),
    ((156, 52, 286, 416), (44.5, -153.), "3297509bf1393e7ed588385101431e5308f215d230c854b19406dd46af014ca1"),
    ((52, 52, 728, 234), (44.5, 29.), "3541d20d8236f194d7db8ef00edf539eb45f19e71a9dea20c0c51796db7f0f75"),
    ((52, 52, 728, 234), (-293.5, 29.), "0e89c92f31e608a68da7a10d88750bae0fdbd73a1ead6d6c6f77b6c1a42c5a00"),
    ((52, 104, 728, 182), (43.5, 29.), "fadffb44621e9951d04b7ae99a8fd082b35f33b22779896787ebce47907f518a"),
    ((52, 104, 728, 182), (-293.5, 29.), "4af88c47e5b48a5054e3d9387bb1d6e9171cb82df38293000c2ae65b7ce8cbb2"),
)


def _layout(band, origin):
    left, top, right, bottom = band
    dx, dy = origin[0] - 52, origin[1] - 52
    x, y = max(0, left + dx) / 427, max(0, top + dy) / 240
    r, b = min(427, right + dx) / 427, min(240, bottom + dy) / 240
    box = {"x_min": x, "y_min": y, "x_max": r, "y_max": b}
    outline = [{"x": u, "y": v} for u, v in ((x, y), (r, y), (r, b), (x, b))]
    # FUN_0089a080: vertical strips include the two corners. The
    # horizontal strips span the interior width, with no corner overlap.
    strips = (("left", left - 52, top - 52, left, bottom + 52),
              ("right", right, top - 52, right + 52, bottom + 52),
              ("up", left, top - 52, right, top),
              ("down", left, bottom, right, bottom + 52))
    visible = tuple((side, u + dx, v + dy, w + dx, h + dy, u, v, w, h)
                    for side, u, v, w, h in strips
                    if u + dx < 427 and w + dx > 0 and v + dy < 240 and h + dy > 0)
    return box, outline, visible


_LAYOUTS = tuple((*_layout(band, origin), pin) for band, origin, pin in _CONTROLS)


def match(floor):
    """Require exactly the measured, clipped rectangular outline."""
    for box, outline, layout, pin in _LAYOUTS:
        if matches_json(floor.get("floor_box"), box) and matches_json(floor.get("floor_outline"), outline):
            return layout, pin
    return None


def paired(trace, draws, floor, wall_draw, pin):
    """Verify the floor pass through final presentation and its paired wall upload."""
    if len(draws) > 128:
        return False
    # The caller has bound the observation token. Repeat the geometric
    # measurement directly from this trace to reject substituted evidence.
    current = inspect_floor(trace, draws, {"bind_token": trace[4:68].decode("ascii")})
    if not matches_json(current, floor) or current["status"] != "matched":
        return False
    signatures = draw_signatures(trace, draws)
    return digest(canonical([signatures[floor["draw"]], signatures[wall_draw]])) == pin


def closed(walls, floor_px):
    """The missing side must meet the viewport; the other three enclose the floor."""
    left, top, right, bottom = floor_px
    edges = {"left": (2, left, 0), "right": (0, right, 854),
             "up": (3, top, 0), "down": (1, bottom, 480)}
    if len(walls) != 3:
        return False
    for item in walls:
        axis, edge, limit = edges.pop(item["side"])
        box = item["box"]
        if edge == limit or box[axis] != edge:
            return False
        if axis % 2:
            if box[0] > left or box[2] < right:
                return False
        elif box[1] > top or box[3] < bottom:
            return False
    (_, edge, limit), = edges.values()
    return edge == limit
