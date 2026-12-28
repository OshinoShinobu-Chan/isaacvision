"""Verify the measured non-tutorial dry rooms, including partially covered shots.

The measured backgrounds have a single visible doorway. Their actor batches can
vary only after verification of every source, atlas quad and depth step. No
room type, door state or projectile identity is inferred from this evidence.
"""

import struct

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import tight_box

from ..capture.graphics import records
from ..effects import pure_volleys
from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.draw_templates import draw_signatures
from ..replay.materials import rectangles
from ..replay.validation import effect_mask
from ..visual import screen
from . import ambient, door_edits
from .doors import inspect_doors
from .surface_evidence import geometry

# (grade, shadow composite, player) -> normalized draw stack, door side,
# number of decorative tiles, projected player origin in 854x480.
_BACKGROUNDS = {
    (12, 9, 10): ("ff9799fcfe4a02c1273f203014eeea0ca642aedcc62913fffc667d9715ac5e76", 1, 6, (427, 84)),
    (13, 9, 11): ("e9b79f315ad2890853292f5e7b8ffa40a5afe8d17cd47bbc5ba224bd57f9eca1", 0, 5, (115, 240)),
    (12, 8, 10): ("8325d05d309819e4abe3d6b3687822059080071c5f581db5e0f7141ad4bc2345", 3, 0, (427, 396)),
    (14, 9, 11): ("cbfcad4c315996ef867626f3de991a024681b4ec0f0e25991752294c7044c1a8", 0, 7, (115, 240)),
}
# Player-only stacks, including the 24-draw pilot control and nine other
# light producer or HUD configurations. No extra actors are allowed here.
# Complete draw signature -> (door slot, decoration count, doorway ablation digest).
_LEFT_EMPTY = "b28b865bdc8194c1aab81841811df5d6e8fe064d5acecf3090a08c1801d2ce9a"
_TOP_SURFACE = "bde0ce5a3b52670ed458a56fc853de09fa1d732b6b24d97337cfef62511cd893"
_EMPTY_STACKS = {
    "1d99ecfbfbf9621eba6c55e2edbbb9dd1bd3703ce649b2b418d41bf0cbeff463": (1, 6, _TOP_SURFACE),
    "8c48751ebfad90e2f4b930487d37652734fec5e2af157229077593e111123e25": (
        2, 6, "e8282e9c6b9fa12ae86582276bdea35eb7036149616d713eb58c2f74771a7269"),
    "526a826b88aabbe8f2ee27f113ec90a47b96b816a4a03b899be83d360b007639": (
        1, 4, "d0ce55f566e4932f7a8a0c02bb9d261cc3a76c535ea5af1d4177d26e6ebc55e1"),
    "2e683cd092904e410c95f425d590edcbdb6cb8df2d73db4233c78b44068ac887": (
        3, 4, "1cc1b7df9c2cf0e51938c0ea99a484a2e2e3b290b07b84ed3d1911d8a9069635"),
    "77664d0ead823359e7992f78cd458bca364f1c5363c1f4b0adb80b56f1e819c6": (0, 2, _LEFT_EMPTY),
    "4ff61a4abf3caaeda44217313133215a78a42dec4e61108968a9371caab26b11": (0, 3, _LEFT_EMPTY),
    "b235c07ddfb54a760c3ae733ecde34b8d45acdeeecfb60f33ed6dc3bc8168763": (0, 5, _LEFT_EMPTY),
    "0a6bf64e9956dc271ab718b9f41254ad016e6bba77524fa047f0917f2bc7b186": (
        1, 7, "2a71dfc8e0372494c7b41dd92684f1bf05cdf0b9e328fb182d5c4506f46d1611"),
    "de067a10ec467ceef0a202b587f740d43712b69b51876d6178835eb561498919": (
        3, 1, "b8bdeecf59b836b9ccbedfd6a790d625bfb5a74abdeba7b164a29498e3498c64"),
    "47e2e6a3d8a86ecc68c353fb8bfa7496e729dad701d106b4471fd779dcd670ee": (
        1, 7, "9fedc2be5209c0fcb244b95833a086a189590399b16a01c1b6c6beab7189e918"),
}
_ORIGINS = ((115, 240), (427, 84), (739, 240), (427, 396))
_DOOR = {
    0: (60, (27, 190, 93, 288), 4852),
    1: (7, (379, 0, 477, 48), 2672),
    2: (74, (761, 192, 827, 290), 4852),
    3: (127, (377, 418, 475, 480), 4464),
}
# Each signature covers the interior, frame and joint masks, their visible
# extents and final RGB. This table is only for scenes with visible actors.
_DOOR_SURFACES = {
    (7, 0): frozenset((
        "fa8163e21aea835d776c776bdc574928132e5580b036ac90e94819b4bdb273e4",
        "f897040fd14fba925c9717e59d6b9344622eb698a9c8e864f35d663ea7ac3f70",
        "412960fcc0d4da09626fe996592262d196dc3196f970fcd0ad5c8d5c9203cc0f")),
    (9, 0): ("e67a446c61179e1d1eeb8d72e6312460c286713e002b93cf85360c17df12e54e",),
    (8, 1): ("50a74c3d3501c7a6ca2aa10a2e79df3646ce9e398de358d5f94468aa11749edb",),
    (6, 3): ("4fd662357fdb6dd642d19314c2fc3d7b48b36aa7d0f9c027e32f0ab0f991e526",),
    (7, 3): ("8126d67bf343e48566295c179a9e1645b276bbd3577c18ffa47f11e8527ea863",),
}
_ADDRESSES = (frozenset(_DOOR_SURFACES) | {(7, slot) for slot, _, _ in _EMPTY_STACKS.values()}
              | {(s.door, s.slot) for table in (ambient.STACKS, ambient.PROJECTILE_STACKS)
                 for s in table.values()})
_BORDER = frozenset(i for i in range(135) if i // 15 in (0, 8) or i % 15 in (0, 14))
_PROPS = "gfx/grid/props_01_basement.png"
_NORMAL = "gfx/grid/door_01_normaldoor.png"
DISPLAY_LAYOUT = (22, 9, 17)
_DISPLAY_BACKGROUND = (3, 4, (427, 396))


def _require(value, reason, rule="AL-ENU-01"):
    if not value:
        raise ReplayError(rule, reason)


def supported(layout):
    """Select the composition checker only; the tuple alone proves nothing."""
    return layout in _BACKGROUNDS or layout in (DISPLAY_LAYOUT, pure_volleys.SINGLE_LAYOUT)


def normal_door_boxes():
    """Return the supported slot and visible box pairs for checking 6B outputs."""
    return tuple((slot, box) for slot, (_, box, _) in _DOOR.items())


def _composition(trace, draws, layout, count):
    grade, shadow, player = layout
    signature, _, _, _ = _BACKGROUNDS[layout]
    _require(0 <= count <= 128 and len(draws) == grade + 12
             and draws[0]["triangles"] == 2 * (count + 1), "incomplete dry-room batch")
    depths = [-1.]
    for _ in range(160):
        depths.append(struct.unpack("<f", struct.pack("<f", depths[-1] - .01))[0])
    start = 0

    def normalize(i, vertices, arrays):
        nonlocal start
        if i and not 4 <= i < grade:
            return vertices, arrays
        pos = arrays.get(0)
        _require(vertices > 0 and not vertices % 6 and pos and pos[:3] == (3, 0x1406, 0)
                 and len(pos[3]) == vertices * 12 and start + vertices // 6 <= len(depths),
                 "invalid dry-room vertex batch")
        xy = bytearray()
        for j, (point, z) in enumerate(struct.iter_unpack("<8sf", pos[3])):
            _require(z == depths[start + j // 6], "unverified dry-room depth progression")
            xy.extend(point)
        if i:
            start += vertices // 6
        # Only shadow and atlas batches are variable. Their complete attributes
        # and sources are checked separately by inspect_shadows/inspect_projectiles.
        if i == 0 or shadow < i < grade - 1 and i != player:
            return 0, {k: (*v[:3], b"") for k, v in arrays.items()}
        if i in (player, grade - 1):
            return vertices, {**arrays, 0: (*pos[:3], bytes(xy))}
        return vertices, arrays

    try:
        signals = draw_signatures(trace, draws, normalize=normalize)
    except ReplayError:
        raise
    except ValueError as exc:
        raise ReplayError("AL-ENU-01", "invalid dry-room draw inventory") from exc
    _require(digest(canonical(signals)) == signature, "unverified dry-room background or composition")


def _grid(obs, slot, count):
    return _checked_grid(obs, (slot,), count)


def check_start_grid(obs):
    """Require the measured three door cells and a bare border with no hidden overlays."""
    _checked_grid(obs, (0, 2, 3), 0)


def _checked_grid(obs, slots, count):
    # FUN_007b0e80:338–339 adds one border cell on each side. A partial
    # observation of a larger grid must never pass as this closed 15x9 grid.
    # This veto does not supply any of the visual geometry or room type.
    config, shape = obs.get("room_config"), obs.get("shape")
    _require(type(config) is list and len(config) == 10 and type(shape) is int and shape in (1, 2, 3)
             and type(obs.get("config_shape")) is int and all(type(v) is int for v in config[3:6])
             and config[3] == obs["config_shape"] == shape and config[4:6] == [13, 7],
             "unverified dry-room grid dimensions")
    cells, doors = obs.get("grid"), obs.get("doors")
    _require(type(cells) is list and len(cells) == len(_BORDER) + count and all(
        type(g) is dict and all(type(g.get(k)) is int for k in (
            "index", "type", "source", "variant", "state", "animation_frame", "overlay_frame"))
        and g["source"] == 4097 + g["index"] and 0 <= g["index"] < 135
        and g.get("overlay_animation") == "" and g["overlay_frame"] == -1 for g in cells),
        "unsupported dry-room grid")
    _require(type(doors) is list and len(doors) == len(slots) and all(
        type(d) is dict and all(type(d.get(k)) is int for k in ("slot", "variant", "state", "animation_frame"))
        and type(d.get("sprite")) is str and d["sprite"] and type(d.get("animation")) is str
        and d["variant"] == 8 and (d["state"] == 2 or len(slots) == 3 and d["state"] == 1)
        for d in doors) and {d["slot"] for d in doors} == set(slots),
             "conflicting doorway")
    door_cells = {_DOOR[d["slot"]][0]: d for d in doors}
    indices = {g["index"] for g in cells}
    _require(len(indices) == len(cells) and indices >= _BORDER, "missing or repeated dry-room cell")
    props = []
    for cell in sorted(cells, key=lambda g: g["index"]):
        i = cell["index"]
        kind = 16 if i in door_cells else 15 if i in _BORDER else 1
        _require(cell["type"] == kind
                 and (cell.get("x"), cell.get("y")) == (40 + 40 * (i % 15), 120 + 40 * (i // 15)),
                 "contradictory dry-room cell")
        if kind == 1:
            # FUN_006dbe90 dispatches type 1 to GridEntity_Decoration.
            # FUN_008f2880/008f2c20 also have functional branches; require
            # the plain measured Prop track, sprite and exact projected crop.
            _require(cell["state"] == cell["variant"] == 0
                     and cell.get("sprite") == "gfx/grid/Props_01_Basement.anm2"
                     and type(cell.get("animation")) is str and cell["animation"].startswith("Prop"),
                     "unsupported grid decoration")
            props.append(cell)
        elif kind == 16:
            _require(all(k in cell and cell[k] == door_cells[i].get(k)
                         for k in ("x", "y", "sprite", "animation", "animation_frame", "variant", "state")),
                     "conflicting doorway")
        else:
            _require(cell["state"] == cell["variant"] == 0 and cell.get("sprite") == cell.get("animation") == ""
                     and cell["animation_frame"] == -1,
                     "unexpected border sprite")
    return props


def transparent_prop(texture, crop):
    """Prove the measured Prop34 crop is transparent, including its clamped edge."""
    if (crop != (234, 104, 260, 156) or not texture
            or texture[1:-1] != (256, 256, 0x1908, 0x2600, 0x2600, 0x812F, 0x812F)):
        return False
    payload = texture[-1]
    if (type(payload) is not bytes or len(payload) != 256 * 256 * 4
            or digest(payload) != "bb17d241a470e2776c8a925de4669e59c02b2ae1260b76f678c750730a67b2d4"):
        return False
    rgba = np.frombuffer(payload, np.uint8).reshape(256, 256, 4)
    # NEAREST + CLAMP_TO_EDGE repeats column 255 for u >= 1.
    return not rgba[104:156, 234:].any() and bool(rgba[:, :, 3].any())


def _decorations(props, arrays, lookup, replay, texture):
    xy = rectangles(arrays.get(0), 3, (2, 2))
    uv = rectangles(arrays.get(2), 2, (256, 256))
    _require(len(xy) == len(uv) == len(props), "incomplete decorative quads")
    for index, (cell, rect, crop) in enumerate(zip(props, xy, uv, strict=True)):
        tile = lookup(cell["sprite"], cell["animation"], cell["animation_frame"])
        width, height = crop[2] - crop[0], crop[3] - crop[1]
        cell_x, cell_y = cell["index"] % 15, cell["index"] // 15
        cx, cy = 115 + 52 * (cell_x - 1), 84 + 52 * (cell_y - 1)
        _require(tile["status"] == "candidate"
                 and tile["layers"] == [{"sheet": _PROPS, "crop": list(crop)}]
                 and width == 26 and height in (26, 52)
                 and rect == (cx - width, cy - height, cx + width, cy + height),
                 "unverified decoration crop or placement")
        mask = effect_mask(replay.ablate_primitives(primitive_id(5, 2 * index, 2)), "decoration")
        l, t, r, b = rect
        if (cell["index"], cell["animation"], cell["animation_frame"]) == (61, "Prop34", 0):
            _require(transparent_prop(texture, crop) and not mask.any(),
                     "unverified transparent decoration", "AL-RPL-03")
            continue
        _require(0 < mask.sum() == mask[t:b, l:r].sum(),
                 "missing or displaced decorative contribution", "AL-RPL-03")


def _doorway(game, trace, draws, obs, uploads, replay, draw, slot):
    doors = inspect_doors(game, trace, draws, obs, uploads)
    _require(doors["status"] == "matched" and not doors["unresolved_draws"] and len(doors["doors"]) == 1,
             "unverified dry-room doorway")
    door, = doors["doors"]
    observed, = obs["doors"]
    _require(door["status"] == "matched" and door["slot"] == slot
             and observed.get("sprite") == "gfx/grid/Door_01_NormalDoor.anm2"
             and (observed.get("animation"), observed.get("animation_frame"))
             in door_edits.pose_groups(game, door_edits.NORMAL)[0][1]
             and door["ranges"] == [[draw, 0, 2], [draw, 2, 2]]
             and [q["crop"] for q in door["quads"]] == [[64, 0, 128, 48], [0, 0, 64, 48]]
             and all(q["texture"] == _NORMAL and q["target"] == draws[4]["target"] for q in door["quads"]),
             "unexpected dry-room doorway layers")
    visible = geometry(*replay.ablate_primitives(primitive_id(draw, 0, 2), primitive_id(draw, 2, 2)))
    _require(visible == geometry(*replay.ablate(f"unresolved-{draw}-0")),
             "door group differs from its primitives", "AL-RPL-02")
    _require((visible["box_px"], visible["changed_rgb"]) == _DOOR[slot][1:]
             and visible["mask_sha256"] == visible["native_mask_sha256"],
             "unsupported player overlap at doorway", "AL-RPL-03")
    return draw, slot


def check_address(address):
    """Require a measured dry-room boundary; only 6B can prove the door itself."""
    _require(type(address) is tuple and len(address) == 2 and all(type(v) is int for v in address)
             and address in _ADDRESSES, "unexpected single-door address", "AL-ROOM-02")


def _wall_batch(walls, draw):
    strips = walls.get("walls") if type(walls) is dict else None
    return (type(strips) is list and len(strips) == 4
            and all(type(w) is dict and type(w.get("draw")) is int and w["draw"] == draw
                    and type(w.get("first")) is int for w in strips)
            and {w["first"] for w in strips} == {0, 2, 4, 6})


def check_empty_stack(stack, address, walls, props):
    """Bind a player-only B projection to this draw stack's precise door and four wall strips."""
    rule = "AL-ROOM-02"
    _require(type(stack) is str and (stack in _EMPTY_STACKS or stack in ambient.STACKS),
             "unverified empty-room stack", rule)
    check_address(address)
    extra = ambient.STACKS.get(stack)
    wall, door, slot, count = ((extra.wall, extra.door, extra.slot, extra.props) if extra else
                               (6, 7, *_EMPTY_STACKS[stack][:2]))
    _require(address == (door, slot) and type(props) is int and props == count
             and _wall_batch(walls, wall),
             "empty-room stack disagrees with decorations, walls or door", rule)


def check_empty_player(player, slot):
    """Check the one visible anchor retained in B after excluding proven decorative sprites."""
    _require(type(slot) is int and slot in _DOOR, "invalid single-door slot", "AL-ROOM-02")
    x, y = _ORIGINS[slot]
    _require(player == [(x - 28, y - 62, x + 28, y + 4)],
             "single door disagrees with measured world", "AL-ROOM-02")


def actor_addresses(lanes):
    """Return compatible doors for a checked projectile or pedestal inventory."""
    if lanes["pedestal_item"]:
        if len(lanes["pedestal_item"]) != 3:
            return set()
        backgrounds = [(DISPLAY_LAYOUT, _DISPLAY_BACKGROUND)]
    elif lanes["projectile"]:
        if lanes["player"] == [(399, 22, 455, 88)]:
            pure_volleys.check_geometry(pure_volleys.SINGLE_STACK, lanes)
            return {(7, 1)}
        # Between the shadow and the light transfer, the player occupies one
        # draw. The 24-draw player-only control has no projectile batch.
        backgrounds = [(layout, data[1:]) for layout, data in _BACKGROUNDS.items()
                       if layout[0] - layout[1] > 3]
    else:
        return set()
    positions = {(layout[1] - 2, slot, origin) for layout, (slot, _, origin) in backgrounds}
    return {(draw, slot) for draw, slot, (x, y) in positions
            if lanes["player"] == [(x - 28, y - 62, x + 28, y + 4)]}


def check_projectile_stack(stack, address, walls, lanes):
    """Bind the measured player and ordered shot geometry to this specific doorway."""
    control = ambient.PROJECTILE_STACKS.get(stack) if type(stack) is str else None
    _require(control and address == (control.door, control.slot)
             and _wall_batch(walls, control.wall)
             and not any(items for k, items in lanes.items() if k not in ("player", "projectile"))
             and digest(canonical([lanes["player"], lanes["projectile"]])) == control.geometry,
             "projectile stack disagrees with visible geometry", "AL-ROOM-02")


def normal_door(address, replay, *, empty_stack=None, projectile_stack=None, pure_stack=None):
    """Check the ordinary-door appearance and complete pose pool for 6B only."""
    rule = "AL-ROOM-02"
    check_address(address)
    draw, slot = address
    ids = tuple(primitive_id(draw, i, 2) for i in (0, 2))
    inventory = {p.id: p.replacements for g in replay.inventory for p in g.primitives}
    _require(inventory.get(ids[0]) == door_edits.KEYS[door_edits.NORMAL] and inventory.get(ids[1]) == (),
             "incomplete single-door replacement inventory", rule)
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    parts = []
    for keys in (ids[:1], ids[1:], ids):
        native, mask = replay.ablate_primitives(*keys)
        geo = geometry(native, mask)
        _require(geo["changed_rgb"] and geo["native_mask_sha256"] == geo["mask_sha256"],
                 "missing single-door layer", "AL-RPL-03")
        parts.append((geo["box_px"], geo["changed_rgb"], geo["mask_sha256"], digest(rgb[mask].tobytes())))
    _require(geo == geometry(*replay.ablate(f"unresolved-{draw}-0")),
             "inconsistent single-door contribution", "AL-RPL-02")
    if pure_stack is not None:
        _require(pure_stack == pure_volleys.SINGLE_STACK and address == (7, 1)
                 and empty_stack is None and projectile_stack is None, "changed pure volley door address", rule)
        surfaces = (_TOP_SURFACE,)
    elif projectile_stack is not None:
        control = ambient.PROJECTILE_STACKS.get(projectile_stack) if type(projectile_stack) is str else None
        _require(empty_stack is None and control and address == (control.door, control.slot),
                 "changed projectile door address", rule)
        surfaces = (control.doorway,)
    elif empty_stack is None:
        surfaces = _DOOR_SURFACES.get(address, ())
    else:
        _require(type(empty_stack) is str, "invalid empty-room stack", rule)
        extra = ambient.STACKS.get(empty_stack)
        if extra:
            _require(address == (extra.door, extra.slot), "changed ambient door address", rule)
            surfaces = (extra.doorway,)
        else:
            control = _EMPTY_STACKS.get(empty_stack)
            _require(control and address == (7, control[0]), "changed empty-room door address", rule)
            surfaces = (control[2],)
    _require(digest(canonical(parts)) in surfaces, "unverified door appearance", rule)
    # At the upper boundary CoinOpen:25 (5% shutters) and the two-layer
    # pose give identical complete inputs. The other sides distinguish them.
    matches = ("door-0", "door-69") if slot == 1 else ("door-0",)
    _require(replay.matching_candidates(ids[0], f"door-{slot}", lambda rgb: rgb) == matches,
             "missing or unexpected ordinary-door pose", rule)
    return slot, geo["box_px"]


def background(game, trace, snap, obs, layout, materials, uploads, lookup, replay, *, slot, count, origin):
    """Check the common dry floor decorations, door layers and observed player anchor."""
    _, shadow, _ = layout
    draws = snap["draws"]
    entities = obs.get("entities")
    _require(type(snap.get("source_channels")) is int and snap["source_channels"] == 2
             and "protected_sources" not in obs
             and obs.get("has_water") is False and type(obs.get("players")) is int
             and obs["players"] == 1 and type(entities) is list and 1 <= len(entities) <= 4096
             and all(type(e) is dict and type(e.get("source")) is int and type(e.get("type")) is int
                     for e in entities), "unverified dry-room sources")
    players = [e for e in entities if e["source"] == 1]
    _require(len(players) == 1 and players[0]["type"] == 1 and all(
        type(players[0].get(key)) in (int, float) and abs(2 * players[0][key] - value) <= .001
        for key, value in zip(("screen_x", "screen_y"), origin, strict=True)), "changed player origin")
    props = _grid(obs, slot, count)
    if props:
        _require(materials["draws"][5] == [{"kind": "upload", "unit": "0", "paths": [_PROPS]}],
                 "ambiguous decoration upload")
        texture_id = draws[5]["samplers"]["0"]["texture"]
        texture, index = None, -1
        for kind, data in records(trace):
            if kind == "texture" and data[0] == texture_id:
                texture = data
            elif kind == "draw":
                index += 1
                if index == 5:
                    _decorations(props, data[2], lookup, replay, texture)
                    break
        _require(index == 5, "missing decoration draw")
    return _doorway(game, trace, draws, obs, uploads, replay, shadow - 2, slot)


def empty_layout(trace, snap, materials, floor):
    """Identify the measured dry backgrounds; the full source partition is still required."""
    if ("colorize_in" in floor or floor.get("draw") != 4
            or len(snap["draws"]) not in (25, 26, 28, 29, 30, 31, 37)):
        return None
    hud = screen.background_hud(snap, trace, floor, materials)
    if hud is None:
        return None
    extra = ambient.STACKS.get(hud.stack)
    if extra is not None:
        layout = (hud.grade, extra.door + 2, hud.player)
        return layout, extra.slot, extra.props, _ORIGINS[extra.slot], extra, hud.stack
    if hud.stack not in _EMPTY_STACKS:
        return None
    _require(hud.player == 10 and hud.light == 11, "unexpected single-player layout")
    slot, count, _ = _EMPTY_STACKS[hud.stack]
    return (hud.grade, 9, hud.player), slot, count, _ORIGINS[slot], None, hud.stack


def projectile_layout(trace, snap, materials, floor):
    """Select a calibrated dry background with independently tagged ambient layers."""
    if len(snap["draws"]) not in (34, 38) or floor.get("draw") != 4 or "colorize_in" in floor:
        return None
    hud = screen.background_hud(snap, trace, floor, materials)
    if hud is None or hud.stack not in ambient.PROJECTILE_STACKS:
        return None
    extra = ambient.PROJECTILE_STACKS[hud.stack]
    _require(hud.question and hud.map_icon and not hud.hidden, "unverified projectile HUD")
    return (hud.grade, extra.door + 2, hud.player), _ORIGINS[extra.slot], extra, hud.stack


def prepare(game, trace, snap, obs, layout, materials, uploads, lookup, shots, replay, *, displays=None):
    """Check the complete background and return the exact actor partition and hero origin."""
    grade, shadow, player = layout
    draws = snap["draws"]
    if layout == DISPLAY_LAYOUT:
        # measured_stack binds all draws except the three variable fronts.
        # measure_displays subsequently checks those against the full pool.
        _require(shots is None and displays is not None and set(displays.ranges) == set(range(2, 8)),
                 "unverified three-display partition")
        slot, count, origin = _DISPLAY_BACKGROUND
    elif layout == pure_volleys.SINGLE_LAYOUT:
        _require(displays is None and shots["status"] == "candidate" and len(shots["projectiles"]) == 2
                 and pure_volleys.find(trace, draws) == pure_volleys.SINGLE_STACK,
                 "unverified single-door projectile batch")
        slot, count, origin = 1, 6, _ORIGINS[1]
    else:
        _require(displays is None and shots["status"] == "candidate", "unverified dry-room projectile batches")
        _, slot, count, origin = _BACKGROUNDS[layout]
        _composition(trace, draws, layout, len(shots["projectiles"]))
    doorway = background(game, trace, snap, obs, layout, materials, uploads, lookup, replay,
                         slot=slot, count=count, origin=origin)
    expected = {1: ((player, 0, 4),)}
    if displays is not None:
        return {**expected, **displays.ranges}, origin, doorway
    _require(all(e["type"] == 9 and (e.get("overlay_animation"), e.get("overlay_frame")) == ("", -1)
                 for e in obs["entities"] if e["source"] != 1), "unexplained dry-room actor")
    batches = set(range(shadow + 1, grade - 1)) - {player}
    addresses = {(n, first) for n in batches for first in range(0, draws[n]["triangles"], 2)}
    for tile in shots["projectiles"]:
        key = tile["draw"], tile["first"]
        source = tile["source"]
        _require(key in addresses and source not in expected, "crossed dry-room projectile")
        expected[source] = ((*key, 2),)
        addresses.remove(key)
    _require(not addresses, "unclaimed dry-room sprite")
    return expected, origin, doorway


def shot_stencils(trace, draws, grade, *, map_icon=False, question=False):
    """Recover the opaque parts of the fixed HUD and the verified 32x32 shot tile."""
    if question:
        _require(map_icon and grade in (21, 25) and len(draws) == grade + 13, "unsupported question HUD")
        addresses = range(grade + 1, len(draws) - 1)
        expected_hud = "f72244e667e01dea78a630bb373f28ad3f7077bbdd9efdad9f8a0ab972dad6d2"
    elif map_icon:
        _require(grade == 18 and len(draws) == 31, "unsupported extra map icon")
        addresses = (19, 21, 29)
        expected_hud = "55cc6bccdceac58a7888e02c68d0fd088d8f21d2e1836bd1e4e89e2fbd6bcc0f"
    else:
        addresses = (grade + 1, grade + 10)
        expected_hud = "6cb7d7b5b19d922e8874ac8c12428ea3ff3b986ffe7cf27b9ad3466d685e8abe"
    atlas = {s["texture"] for d in draws for s in d["samplers"].values()
             if s["rgba_sha256"] == "935b65999c00b7de0d8902724d9902b482fabaf3c526deab0d986589e1c82813"}
    _require(len(atlas) == 1, "missing or duplicate projectile upload")
    wanted = atlas | {draws[i]["samplers"]["0"]["texture"] for i in addresses}
    images, batches = {}, []
    for kind, data in records(trace):
        if kind == "texture" and data[0] in wanted and data[-1] is not None:
            images[data[0]] = np.frombuffer(data[-1], np.uint8).reshape(data[2], data[1], 4)
        elif kind == "draw":
            batches.append(data[2])
    _require(images.keys() == wanted, "missing overlay or projectile texture")
    hud = np.zeros((480, 854), dtype=bool)
    for i in addresses:
        image = images[draws[i]["samplers"]["0"]["texture"]]
        xy = rectangles(batches[i].get(0), 3, (2, 2))
        uv = rectangles(batches[i].get(2), 2, image.shape[1::-1])
        _require(len(xy) == len(uv) > 0, "unverified occluding HUD quads")
        for (x, y, r, b), (u, v, right, bottom) in zip(xy, uv, strict=True):
            cover = (image[v:bottom, u:right, 3] == 255).repeat(2, 0).repeat(2, 1)
            _require(0 <= x < r <= 854 and 0 <= y < b <= 480 and cover.shape == (b - y, r - x),
                     "unsupported foreground projection")
            hud[y:b, x:r] |= cover
    tile = images[atlas.pop()][64:96, 160:192, 3] == 255
    _require(digest(hud.tobytes()) == expected_hud
             and digest(tile.tobytes()) == "176d0cdeffab520090248ac8fd4c356bc7c3a37fa83209b7dacab5bbba434297",
             "unverified opaque shot or HUD support")
    return hud, tile[10:22, 10:22].repeat(2, 0).repeat(2, 1)


def visible_shot(stencils, envelope, masks):
    """Require the exact tile minus proven HUD or equal-color crossing pixels."""
    occluded, support = stencils
    native, mask = masks
    x, y, r, b = envelope
    _require(0 <= x < r <= 854 and 0 <= y < b <= 480 and (r - x, b - y) == (24, 24),
             "unsupported shot envelope", "AL-RPL-03")
    expected = support & ~occluded[y:b, x:r]
    _require(np.array_equal(native, mask) and np.array_equal(mask[y:b, x:r], expected)
             and 0 < mask.sum() == expected.sum(), "unverified shot occlusion", "AL-RPL-03")
    return tight_box(mask)
