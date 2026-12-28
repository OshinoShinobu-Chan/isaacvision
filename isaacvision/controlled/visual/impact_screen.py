"""Single-frame screen evidence during native attacks and camera shake.

Require the measured HUD, its transfers, a visible player and a visible
effect. This proof supplies no resource values, action phases or world labels.
"""

import numpy as np

from isaacvision.dataset.replay import ReplayError

from ..capture.graphics import records
from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.draw_templates import draw_signatures
from ..replay.materials import SPRITE_SHADER, rectangles
from ..replay.validation import effect_mask
from ..room.floor import FLOOR_SURFACE

_RULE = "AL-SCR-01"
_PLAYER = "gfx/characters/costumes/character_001_isaac.png"
_BEAM = "gfx/characters/costumes/costume_megablast.png"
_CARD = "gfx/ui/ui_cardfronts.png"
_SUBJECTS = {
    # upload, triangles per draw, minimum changed pixels in the play area
    1: ("gfx/items/collectibles/collectibles_033_thebible.png", 2, 1000),
    2: ("gfx/effects/effect_018_giantlaser.png", 4, 16000),
    3: ("gfx/items/collectibles/collectibles_483_mamamega.png", 2, 1000),
    4: (_CARD, 2, 600),
    5: (_PLAYER, 4, 1500),
    6: ("gfx/monsters/classic/monster_122_host.png", 2, 2000),
    7: ("gfx/bosses/rebirth/088_megamaw.png", 2, 15000),
}
_EVENT_UPLOADS = {path for path, _, _ in _SUBJECTS.values()} - {_PLAYER}
# The two measured small-map surfaces use the same HUD target and
# placement. They can occur independently of which item is held.
_MAP = "cf3ac1211042b4381182c6a3a2f21be60be5170a2913d3a21af03c9f08145f5a"
_ALT_MAP = "6a848dfec46a78f2fc6b4acf493be387a247949bd937bdc6ed4e826f71b54fa2"
# From the small map through the last HUD sprite, after cancelling one
# common translation. Every vertex, atlas upload and shader stays bound.
_HUD = {
    "83b62fe9876d7daa82da6012e594890bd04167c3bc0b62cc543fc1267ccf4892": "plain",
    "ecfefb69aa0615392bfe15850f6b16a3ae5e2e6b33e6a7bb65d5c7bd1dbed892": "book",
    "410e901d892c461cfc9180f8bea640fb9f6165a72298fd05d2fadd71da5852a2": "beam",
    "ded0291a5deb800fe0338b9aa27f8f23c3738a81dbe8ab56781abd730f18261b": "blast",
    "fb1d4c7cd688ad5178103605a7043d333f11b2f38156bab80c91c7372842f50c": "boss",
    "f1948333bef2ec1213da6b22b66b08045bd76e19e51f86c6465bcc62ea01136c": "boss",
}
_LAYOUT = {1: "book", 2: "beam", 3: "blast", 4: "plain", 5: "plain", 6: "plain", 7: "boss"}
# Full-viewport color grades, optional bloom, and the identity gamma copy.
# The producing draw is bound separately so a variable number of world
# sprites does not change the signature of the transfer.
_GRADE = {"ebb519d797d15294823b80f4dc52047ab15be127e0a2261bf155f8d4dd067721",
          "b2da3b7d17d936e937f7f64024a0070834724c8107977e91c48aed100e0ef49c",
          "6287a13bada8262ac84bfac6919ef8cd6623eda4d9ba26d6c455fa6ac891d164"}
_BLOOM = {"a8b0c32ef56f237d083186cb2344a42677f23759600cf55efad0a913f2803e8d",
          "7fd91b4ae812c024da2493c4900e72fd0cf3821a79d224d4cbe5e215d4a1ab46"}
_COPY = {"7a0131df7d6eaf5e3fe39a02609f911ae9a61ee7729a4ae4d6bdd93112af146f"}


def _require(condition, reason):
    if not condition:
        raise ReplayError(_RULE, reason)


def _translated_hud(trace, draws, start, end, dx, dy):
    """Undo camera shake only on the single measured HUD surface."""
    def normalize(n, count, arrays):
        if not start <= n < end:
            return count, arrays
        xyz = arrays.get(0)
        _require(xyz and xyz[:3] == (3, 0x1406, 0) and len(xyz[3]) == count * 12 and count <= 36,
                 "invalid impact HUD positions")
        vertices = np.frombuffer(xyz[3], "<f4").reshape(-1, 3).copy()
        vertices[:, :2] -= (dx / 2, dy / 2)
        return count, {**arrays, 0: (*xyz[:3], vertices.tobytes())}

    hud = draw_signatures(trace, draws, normalize=normalize)[start:end]
    if len(hud) > 1 and hud[1] == _ALT_MAP:
        hud[1] = _MAP
    return _HUD.get(digest(canonical(hud)))


def _cached_floor(program, arrays, dx, dy):
    """Check the displaced, precomposed surface without inferring room geometry."""
    attributes, stages = program
    slots = {name: slot for slot, name in attributes}
    _require(tuple(sha for _, sha in stages) == SPRITE_SHADER
             and rectangles(arrays.get(slots.get("Position")), 3, (2, 2)) ==
             [(89+dx, 58+dy, 765+dx, 474+dy)]
             and rectangles(arrays.get(slots.get("TexCoord")), 2, FLOOR_SURFACE[:2]) ==
             [(52, 52, 390, 260)], "unknown cached impact surface")


def _transfers(trace, draws, layers, grade, end, *, dx=0, dy=0):
    final = len(draws) - 1
    expected = {grade: _GRADE, final: _COPY}
    if end != final:
        expected[end] = _BLOOM
    programs, textures = {}, {}
    index = -1
    state, uniforms = None, []
    for kind, data in records(trace):
        if kind == "texture":
            uid, *spec, raw = data
            if raw is None:
                textures[uid] = tuple(spec)
        elif kind == "program":
            pid, stages, attrs = data
            programs[pid] = ([(v, name.decode()) for v, name in attrs], [(v, digest(b)) for v, b in stages])
        elif kind == "state":
            state, uniforms = data, []
        elif kind == "uniform":
            _, dtype, name, value = data
            uniforms.append((dtype, name.decode(), None if dtype == 0x8B5E else value.hex()))
        elif kind == "draw":
            index += 1
            pid, count, arrays = data
            if index in (4, 5) and layers[index][0]["kind"] == "unmapped":
                _cached_floor(programs[pid], arrays, dx, dy)
            if index not in expected:
                continue
            source = draws[index-1]["target"]
            _require(draws[index]["samplers"].keys() == {"0"}
                     and draws[index]["samplers"]["0"]["texture"] == source
                     and textures.get(source) == FLOOR_SURFACE and source != state[0]
                     and (state[0] == 0) == (index == final) and len(layers[index]) == 1
                     and layers[index][0].get("last_draw") == index - 1,
                     "unbound impact surface transfer")
            vertices = sorted((slot, *a[:3], digest(a[3])) for slot, a in arrays.items())
            signature = digest(canonical([programs[pid], state[1:], uniforms, count, vertices]))
            _require(signature in expected.pop(index), "unknown impact postprocessing")
    _require(not expected, "missing impact transfer")


def _player(snapshot, layers, grade, obs):
    player, = [e for e in obs["entities"] if e["type"] == 1]
    _require(type(player.get("source")) is int and player["source"] == 1, "unbound impact player")
    groups = [g for g in snapshot["draw_groups"] if g["source"] == 1]
    _require(len(groups) == 1 and groups[0]["id"] == "entity-1", "missing impact player draws")
    parts = []
    found = []
    for part in groups[0]["ranges"]:
        n = part["draw"]
        _require(0 <= n < grade and tuple(part["shaders"]) == SPRITE_SHADER
                 and part["first"] == 0 and part["count"] == snapshot["draws"][n]["triangles"]
                 and len(layers[n]) == 1 and layers[n][0]["kind"] == "upload"
                 and len(layers[n][0]["paths"]) == 1, "unverified impact player sprite")
        found.append(n)
        parts.append((layers[n][0]["paths"][0], part["count"]))
    uploads = [n for n, layer in enumerate(layers[:grade])
               if any(p in (_PLAYER, _BEAM) for source in layer for p in source["paths"])]
    event = obs["impact"]
    expected = [(_PLAYER, 6 if event in (1, 3, 4) else 4)]
    if event == 2:
        expected = [(_PLAYER, 2), (_BEAM, 2)]
    # Only the measured water pass draws a second copy of both player and boss.
    if event == 7 and len(parts) == 2:
        expected *= 2
    _require(found == uploads and parts == expected, "unknown impact player composition")
    return len(parts)


def _subject(snapshot, layers, grade, obs, replay, player_parts):
    """Remove the measured world sprites, excluding copies in the HUD."""
    event = obs["impact"]
    target, triangles, minimum = _SUBJECTS[event]
    found = []
    surfaces = []
    for n, layer in enumerate(layers[:grade]):
        _require(len(layer) == 1, "mixed impact material")
        source, = layer
        if source["kind"] in ("floor_surface", "unmapped"):
            surfaces.append(n)
        if source["kind"] == "unmapped":
            # Shake and distortion can invalidate the plain floor template.
            # Only the early, cached room surface is allowed to be unresolved.
            draw = snapshot["draws"][n]
            tex = draw["samplers"]["0"]
            _require(n in (4, 5) and draw["triangles"] == 2 and tex["rgba_sha256"]
                     and (tex["width"], tex["height"]) == (1024, 512), "unexpected impact surface")
        else:
            _require(source["kind"] in ("upload", "solid", "floor_surface",
                                        "wall_surface_candidate", "render_target"),
                     "unexpected impact layer")
        for path in source["paths"]:
            _require(path == target or path not in _EVENT_UPLOADS, "unexpected impact subject")
            _require(path.startswith(("gfx/backdrop/", "gfx/overlays/", "gfx/grid/", "gfx/effects/"))
                     or path in (_PLAYER, target, "gfx/shadow.png", "gfx/bulletatlas.png")
                     or event == 2 and path == _BEAM, "extra interface or actor before impact HUD")
        if source["paths"] == [target] and source["kind"] == "upload":
            found.append(n)
    _require(surfaces in ([4], [5]), "missing or repeated impact surface")
    copies = {2: 2, 7: player_parts}.get(event, 1)
    _require(len(found) == copies, "missing or repeated impact subject")
    owners = {}
    for group in snapshot["draw_groups"]:
        for part in group["ranges"]:
            if part["draw"] in found:
                _require(part["draw"] not in owners and tuple(part["shaders"]) == SPRITE_SHADER and part["first"] == 0
                         and part["count"] == snapshot["draws"][part["draw"]]["triangles"] == triangles,
                         "unverified impact subject sprite")
                owners[part["draw"]] = group["source"]
    _require(len(owners) == len(found), "incomplete impact subject")
    expected = {2: (7, 6), 5: (1, 0), 6: (27, 0), 7: (262, 0)}.get(event)
    if expected:
        actor, = [e for e in obs["entities"] if (e["type"], e["variant"]) == expected]
        owner = actor["source"]
        expected_owners = [None, owner] if event == 2 else [owner] * len(found)
        _require(type(owner) is int and [owners[n] for n in found] == expected_owners,
                 "unverified impact subject owner")
    else:
        _require(all(v is None for v in owners.values()), "unexpected raised item owner")
    keys = [primitive_id(n, i, 2) for n in found for i in range(0, triangles, 2)]
    mask = effect_mask(replay.ablate_primitives(*keys), "impact subject")
    _require(mask[70:460, 140:714].sum() >= minimum, "impact subject obscured")
    return int(mask.sum())


def _visible(replay, heart, dx, dy, bloom, digits):
    """Bind the exact foreground of the three counter rows to their draws.

    Bloom can turn surrounding pixels white. In that case only screen
    presence is tested; the ordinary numeric task still has to prove its
    own complete, unambiguous glyph match on the original model input.
    """
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    player = effect_mask(replay.ablate("entity-1"), "impact player")
    _require(player[64:390, 300:554].sum() >= 800, "impact player obscured")
    pixels = {"entity-1": int(player.sum())}

    def contribution(n, triangles):
        ids = [primitive_id(n, first, 2) for first in range(0, triangles, 2)]
        mask = effect_mask(replay.ablate_primitives(*ids), "impact HUD")
        pixels[f"draw-{n}"] = int(mask.sum())
        return mask

    hearts = contribution(heart, 6)
    red = rgb[:, :, 0].astype(np.int16) - rgb[:, :, 1:].max(axis=2) > 80
    _require((hearts & red)[32+dy:64+dy, 120+dx:200+dx].sum() >= 400, "impact hearts obscured")
    for offset, value in enumerate((0, 1, 0)):
        mask = contribution(heart - 6 + 2 * offset, 4)
        x, y = 66 + dx, 92 + dy + 24 * offset
        white = np.all(rgb[y:y+24, x:x+38] == 255, axis=2)
        template = digits["templates"][value][:24]
        expected = np.zeros_like(white)
        expected[:, :template.shape[1]] = template
        _require(expected.any() and (white & mask[y:y+24, x:x+38])[expected].all()
                 and (bloom or np.array_equal(white, expected)), "impact counters obscured")
    return pixels


def prove(snapshot, replay, trace, materials, hearts, obs, digits):
    """Reject an unknown interface, displaced layer, obscured player or missing HUD."""
    try:
        draws, layers = snapshot["draws"], materials["draws"]
        tiles = hearts["tiles"]
        _require(hearts["status"] == "candidate" and len(tiles) == 3 and digits is not None,
                 "missing impact HUD evidence")
        heart = tiles[0]["draw"]
        dx, dy = tiles[0]["box_px"][0] - 168, tiles[0]["box_px"][1] - 32
        grade = heart - 10
        _require(4 < grade and heart < len(draws)-1 and len(draws) == len(layers)
                 and type(dx) is int and type(dy) is int and max(abs(dx), abs(dy)) <= 16
                 and all(t["draw"] == heart and t["first"] == 2*i and t["animations"] == ["RedHeartFull"]
                         and t["box_px"] == [168+dx-24*i, 32+dy, 200+dx-24*i, 64+dy]
                         for i, t in enumerate(tiles)), "unexpected impact heart inventory")
        bloom = layers[-2][0]["kind"] == "render_target"
        end = len(draws) - 1 - int(bloom)
        layout = _translated_hud(trace, draws, grade+1, end, dx, dy)
        _require(layout is not None and layout == _LAYOUT.get(obs["impact"]) and bloom == (layout == "blast")
                 and all(draw["target"] == draws[grade]["target"] for draw in draws[grade+1:end])
                 and all(type(obs["hud"].get(k)) is int and obs["hud"][k] == v
                         for k, v in (("coins", 0), ("bombs", 1), ("keys", 0))),
                 "unknown impact HUD composition")
        _transfers(trace, draws, layers, grade, end, dx=dx, dy=dy)
        parts = _player(snapshot, layers, grade, obs)
        pixels = _visible(replay, heart, dx, dy, bloom, digits)
        pixels["impact"] = _subject(snapshot, layers, grade, obs, replay, parts)
        return pixels
    except ReplayError:
        raise
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise ReplayError(_RULE, "invalid impact screen evidence") from exc
