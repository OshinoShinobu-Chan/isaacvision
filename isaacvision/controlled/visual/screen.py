"""Single-player screen checks for measured Linux presentation paths.

The controlled input preflight binds a focused X11 window to the displayed
RGB. Separate positive templates require the measured player,
world composition and HUD layers to reach the final frame. Pause and console
require separate visual evidence; unknown overlays and conflicting flags reject.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule

from ..capture import impact
from ..capture.graphics import records
from ..capture.segment import check_input, draw_groups
from ..effects import (
    bomb_absence,
    bomb_phases,
    creep_edits,
    effect_volleys,
    landing_templates,
    pure_volleys,
    target_templates,
)
from ..hud.layers.digits import inspect_digits, load_digits
from ..hud.layers.hearts import heart_index, inspect_hearts
from ..io import canonical, digest
from ..replay.backend import primitive_id, replay_stream
from ..replay.draw_templates import draw_signatures
from ..replay.materials import (
    SOLID_SHADER,
    SPRITE_SHADER,
    SURFACE_SHADER,
    material_report,
    rectangles,
)
from ..replay.ownership import spans
from ..replay.validation import checked_spans, matches_json
from ..room import scroll_walls, walls
from ..room.floor import (
    FLOOR_COLORGRADE,
    FLOOR_GAMMA,
    FLOOR_ROOM_TRANSFORM,
    FLOOR_SWAP_TRANSFORM,
    inspect_floor,
)
from ..world import bed_templates
from . import impact_screen, screen_calibration, tinted_screen
from .assets import upload_index

PLAYER = "gfx/characters/costumes/character_001_isaac.png"
_RESOURCE = "gfx/ui/hudpickups.png"
_FONT = "font/pftempestasevencondensed_0.png"
_HEALTH = "gfx/ui/ui_hearts.png"
BOMB = "gfx/items/pick ups/pickup_016_bomb.png"
_SPARK_PATHS = ["gfx/characters/costumes/n_forgotten_bomb_sparks.png",
                "gfx/items/pick ups/bomb_spark.png", "gfx/items/pick ups/bombs/costumes/bomb_spark.png"]
SPARK = [{"unit": "0", "kind": "upload", "paths": _SPARK_PATHS}]
_BODY_UPLOAD = (256, 256, "1b5ed80aeb7b56cf95534cd4a9da919a2131058e6405fd99cd2d04473c9f27ac")
_SPARK_UPLOAD = (128, 64, "a3d9b3f2e5d72d625be477dc5b17ca7679dbc2164796a41ef06a1feecb531bba")
_RAY = "gfx/backdrop/fx_ray.png"
_RAY2 = "gfx/backdrop/fx_ray_2.png"
# Additional 1x1 basement light overlays (1, 2, 3). Their producers, the
# transfer and any subsequent foreground rays must match together. A sampler
# signature by itself binds the last producer's address only.
_LIGHT_OVERLAYS = frozenset((
    "d86c324cbabe675de224fddfa84748e13b44c4480e04d173f2fdfad4bab6c698",
    "a96b3372f5620460d773ade5d62410c016a40aa6cf6c8d7554af72a8c5868c89",
    "39f405cde89170a5c0923da19a9d7805fa55caabb04e56490fc264c3bd641738",
))
_LIGHTING = {
    0: frozenset(("e0845c3ba6c14376b818908609a14f4c973a20bbfe8253c2d7c99c16989c1ff8",
                  "6a9aac4dcaca7553e5a7fc035b77d763a50b65345c45512761fa6b33a6fcb8e0",
                  "3ce247549f63078377a2d5b21175790191d9d561e32c405e470722c7f26f84c6",
                  "029387e53ddf532074db3ad0d3bafc38c69e678fd4cd64ec6a6f05fde5f06ffc",
                  "967a328885e949d4073ad6090bdfe471fcfa1a13490124e376dc70e0b699045d")),
    3: frozenset(("49fbccf6e8c46f23b5beb6084d5b82d406092c868562c440b1db880ce82fa95d",)),
    5: frozenset(("8548525a907d7a3bc6f475e5dc03c33817d89e17407a17e76e6c4a26e46ff416",
                  "da238f28c2490bb5011a6f003a776a7cc3ea76300233a275906bf0a8dc968496")),
}
_TINY = frozenset(("gfx/effects/effect_021_tiny bug.png", "gfx/effects/effect_033_tiny fly.png"))
HUD = ("gfx/ui/minimap1.png", "minimap_surface_candidate", _RESOURCE, _FONT, _RESOURCE,
        _FONT, _RESOURCE, _FONT, _RESOURCE, _HEALTH)
_HUD_XY = {
    0: [(694, 32, 822, 160)], 1: [(698, 36, 796, 122)],
    2: [(40, 88, 72, 120)], 4: [(40, 112, 72, 144)], 6: [(40, 136, 72, 168)],
    8: [(48, 168, 80, 200)],
}
FORMS = {
    "gfx/grid/door_01_normaldoor.png", "gfx/grid/door_02_treasureroomdoor.png",
    "gfx/grid/door_04_selfsacrificeroomdoor.png", "gfx/grid/props_01_basement.png",
    "gfx/grid/rocks_basement.png", "gfx/grid/grid_poop_1.png", "gfx/grid/grid_poop_2.png",
    "gfx/grid/grid_poop_3.png", "gfx/grid/effect_ember.png", "gfx/grid/grid_fireplace.png",
    "gfx/effects/effect_005_fire.png", "gfx/effects/effect_009_poof01.png",
    "gfx/effects/effect_016_bloodpool.png", "gfx/bulletatlas.png",
    "gfx/items/levelitem_001_itemaltar.png", "gfx/monsters/classic/monster_000_bodies01.png",
    "gfx/monsters/classic/monster_024_frowninggaper.png", "gfx/monsters/classic/monster_029_horf.png",
    PLAYER, "wall_surface_candidate",
}
_WHITE = (1.,) * 4
_POINTER = "/screen/playable"
_RULE = "AL-SCR-01"

# The additional HUD layouts have different player stacks, font intervals
# and suffixes. Hash the verified draw structure, including the producers,
# instead of inferring the absence of an overlay from the character or a
# suffix length. Entries: external branch, player layers, color grade, hearts.
# Restricted to independently reproduced controlled HUD layouts.
DUAL_CARD_LAYOUT = "cad63f8391686549093857e137374c534f26acc22509091fb38030d9bf36e028"
ACTIVE_LAYOUT = "0bfa28aad20df6530fd08ac3fdad60b88b6d7df3a0f0214e819ecda72d1e4370"
SPELL_LAYOUT = "fe4c29a12088553ca86ec87cac00a6fb5bcfb17588460c3078bafd7835a48a85"
_SPELL_BASE = (
    SPELL_LAYOUT,
    "3de944259079b5edf888a2841a8fd9201095c39ab3c928b475fa02211376c15f",
    "79042e1e319e11f05ffe2f5299920392bbe9df57eb20f2bfa005e3b2af2f4d86",
    "b697e3a680f48f9a758bf7fe8592d8a5b007e4bb4bb3d481ca57506ae0e83541",
    "b01ec44c0a18e389a6907574fd81776add7f87088511bda7a1df4ab022d6d824",
    "37c49fd27d2cd0b7fa95a0fcb5bd49048e4cdc86ed07df3aee81c1b8898495af",
    "8d82a7ef7e77b60bd7da9b1af24619f2207153c66935c569252d84c17eba222d",
    "8f0360eecda85877a03bccb234236dfe1ae6ca2d2c10e02c34f130e7c7581b3f",
    "efbb4f2ba1f4c8bda5453ab7bdab76e7cab6255a651c19c085b51539479fc5ee",
    "1a3298e46087e76d2bd00b0224127f8a7b51ea406822a339c395a3ba60628586",
)
# Additional seeds vary both the player layer offset and the number of
# foreground effects before the color-grade pass. Bind both independently.
SPELL_LAYOUTS = {
    **dict.fromkeys(_SPELL_BASE, (12, 16)),
    "afdd413d479de798a11919d20a7a7f8429ec16da738fc14e2f88fcf0a461839b": (10, 14),
    "9b4bb11798fd942bcd5b93ce73ad3d1d96fabef9202ae0afc6aaf8282fe3400c": (13, 18),
    "b21bd26dd486dcb0f7aa75c64127e96e83246f811680c349ac3ea11e10d7154e": (10, 17),
    "79b63eadb1297e1eaa60595d6a3f2af06d20be20f5f417736f8661d57ee73ac7": (12, 16),
    "0b10d2b351a53df43904e62a5df44e6dbe602e155dfdbe682e138434b1e6f87f": (10, 14),
    "d8762fae1e2ae5c35e191e3998ee191963c4931573bd70ccebd1588c9cd29b21": (12, 17),
    "78f462884788f44a4cd9d94d7ac1d811c953b1a9b41bcdf8103f6ab2d992925a": (10, 14),
    "35d7f971ad5fd6df449d124a2bb2086b2b95dbc11114bfa307581c85c1a69553": (12, 21),
    "0d0f397096b491ca5b463c9ea07d5988e3f9a971be9833028f5a9c581bf74053": (10, 17),
    "00ad629a548afc7649192182f0ac8fcab2041470870d083a7b1355425aa0dcc7": (13, 18),
}
# Dry three-door room and the same ten HUD draws, then a shadow/face pair
# in slot 0. The six measured structures include the final copy and exact
# gold phase. Membership authorizes geometry only, never icon identity.
TRINKET_LAYOUTS = frozenset((
    "d5e59100c560046bf75208f138e7095038e05a325f4c1cbf643e6738af8e3e68",
    "ce1549cd216afa0f2d0419164f14b2280d0a5a2dd2f67f08d7faa3736dd55252",
    "0704dc2c4f296b3e3af909c4475f6614fa517099fe34d410056d56c59b0bbdfa",
    "bb71d17594918722513080ff5636334720b9be7f7eecb31275a344fb0ff9d71f",
    "289b56959b48d2d169db51860dd05b75ebda9e4b62342d025e873807f18ff1f4",
    "17a4a8999a4e2fb21dab25c4237bf2c74b76174d3c7398df36bbf861004fa77e",
))
# The two-slot observation has an extra costume between the player body
# and head. Include both independent draws and a verified four-quad batch.
TRINKET_PAIRS = frozenset((
    "04d5e3132f4c1e1de8aaab94e201f55c503c4cc3292911f167bab07c1a19b959",
    "70f4f7ad23ac055a4abed8f9902296ee840211821d4f1da42df7cf0ff21f0f8c",
    "8dd42fdd53e019e0c45c72be2ac11efa795cc02f5dd8deee13393e1c7cd63bb0",
    "c38ef1abd829667120bf69a392f122aacb91be34287a04bfb34936a064e16c42",
    "d232e8a555fdc27e12d1b6d231cb971f088ca95c9ba05ebe65b491346b073a14",
    "24c63bf26e5719bd426c3e79fe27d4696d1b2a85e6c617725817a5f4f93898c8",
    "3ab679004e6b224c0acf7255ac13c833194cb43268a2d22df8ec1095177121be",
    "b791d4b3083418048decbd1c09eece916555027bac77f9e2c179a34f3c242775",
    "a7052df02631886c3bd2540ff0a8b1580b76a90caf6b484483d50971bf01f473",
))
DUAL_PILL_LAYOUTS = (
    "752c77cb4825f7c9424718da41086a4b448fe7030f3d9fbf122a9c9a34b9b7d8",
    "8da2be435699d72337131a7362b95edb1c3f3960959adb3746a47e76a0cf9bda",
    "be7fad9f553ba06816c4a715f821510b57a0e15fba44cdc4934d3291b3833ba8",
    "2c9637c1114726feac4988d8805509d81d42d1dc85a294d5199b3d77a12c0a4b",
)
MAP_ROOM = "16af8abddee38ac7da3388df3d69ef767260c6b732b121e1018071fec2e2dec4"
_TALL_ROOM = "11e25ec7a2b5d1684483bdafb40266e6f3224903c885768ac0173e62eff02ca0"
_BOSS_ROOM = "c11f54aa9caa4b2d9ca2832fede6ac51fd1df806a5c2ec650708e99c1bf69fcd"
VARIANTS = {
    MAP_ROOM: (0, (13,), 18, 29),
    _TALL_ROOM: (0, (16,), 18, 28),
    _BOSS_ROOM: (0, (14,), 21, 31),
    "f67f15f8ab4d48fd0a4ddd09f68136ff39d177976b553d40aa607db379540160": (18, (13, 14), 21, 33),
    "d5d2e517328596255d73936262c0be1b9efd2a52b5646f1010d987f6fc28d745": (36, (10, 11), 13, 25),
    **{sig: (25, (p, p+1, p+2), grade, grade+10)
       for sig, (p, grade) in SPELL_LAYOUTS.items()},
    "20c9b91d96bd0938e0568c6b064fcb9c81a9f435292d76fc76952a064b4c1bc1": (21, (10, 11, 12), 14, 24),
    "f0dc9e39d768615fa3f6ead1df3887831c3d2bc335bcf51dfc9fb9ef4758291f": (21, (10, 11, 12), 14, 24),
    ACTIVE_LAYOUT: (0, (13, 14), 17, 27),
    **dict.fromkeys(TRINKET_LAYOUTS, (0, (11,), 13, 23)),
    **dict.fromkeys(TRINKET_PAIRS, (0, (11, 12, 13), 15, 25)),
    DUAL_CARD_LAYOUT: (0, (11, 12), 17, 27),
    **dict.fromkeys(DUAL_PILL_LAYOUTS, (0, (14, 15), 17, 27)),
}

# Mixed HUD and world exposures. Each signature covers the whole stream,
# including the extra map icon, lighting, all HUD suffixes and final copy.
# Values are (floor, player layers, color grade, heart layer, shared overlay).
MIXED = {
    "b383e48858ea38271eaf329faad982b38a642e9892b45d0fd235bb54bbdf7d7c": (4, (18, 19), 22, 32, False),
    "8981acbe8de373ccf08d8cc47550a633588789c16a794b717596f87565fa505b": (4, (15, 16), 18, 29, False),
    "5455dc277cbf48f264da10b38531c0a1b9d8aade6257d53c752e833805da4cd7": (4, (15, 16), 19, 29, False),
    "afacfe647ae164b93ba6402f3b924737bc07eb4454735a6ae5a369e2ee6b423f": (4, (15, 16), 19, 29, False),
    "c18d043f24ce32c11e58523cd7b6ff47af185f3d6cd31a1f75c376503f95426c": (4, (18, 19), 24, 34, True),
    "a31164e3d13e17cacd60a8f23334f54da9f1aff53b696acdbe3f353d2e1ba60d": (5, (16, 17, 18), 21, 32, False),
}
_BAG = (256, 256, "b9a10daf4807c71a35e2c3bd0d78cd90d4b8821006eaf074cdee457163b54fdd",
        ["gfx/characters/costumes/costume_002x_schoolbag.png",
         "gfx/characters/costumes/costume_534_schoolbag.png"])
_LIGHT = (1024, 512, "0588f37077fcc6a982896d870b7a295450c6426cab24f5b06022583688d81d7f",
          ["gfx/overlays/caves/1x1_overlay_1.png", "gfx/overlays/sheol/1x1_overlay_1.png"])


@dataclass(frozen=True)
class _MixedHUD:
    heart: int
    active: dict[str, int]
    trinket: tuple[int, ...]


def mixed_hud(trace, draws):
    """Locate editable slots in a measured mixed stack after the screen gate.

    The special secondary hourglass and non-active pocket have no ordinary
    collectible edit. Each caller still has to verify its own visible labels.
    """
    if len(draws) not in (39, 40, 41, 42, 44):
        return None
    try:
        layout = MIXED.get(digest(canonical(draw_signatures(trace, draws))))
    except ValueError as exc:
        raise ReplayError(_RULE, "invalid mixed HUD presentation") from exc
    if layout is None:
        return None
    heart = layout[3]
    primary = heart + (2 if len(draws) == 41 else 3)
    active = {"primary": primary}
    if len(draws) != 41:
        active["secondary"] = heart + 1
    first = primary + 2
    trinket = (first, first + 1) if len(draws) in (40, 42) else (first,)
    if len(draws) != 42:
        active["pocket_slot_0"] = trinket[-1] + 1
    return _MixedHUD(heart, active, trinket)

# Fixed v1.7.9b presentation at frozen render 41. The pause board with
# selector and stat panel (00917fb0/009155d0) and the console history with
# "Repentance Console" heading (0065e290/008b8a00) have different suffixes.
# The checks below bind those draws, the final RGB patch and two independently
# measured ablations. No frame hash, game flag or commanded key supplies a label.
_PAUSE = "gfx/ui/pausescreen.png"
_STUFF = "gfx/ui/menu_mystuff.png"
_TERMINUS = "font/terminus_0.png"
_OVERLAYS = {
    ("unmapped", _PAUSE, _STUFF, _PAUSE, "font/teammeatfont12_0.png", _STUFF): (
        1, "pause_menu", "b4cc9bc583b4853a6b87e588ee389e398b226343d950d29ce469fbe231daa7d1",
        (376, 164, 632, 276), "ac953dc889e13d0a521f1b2768709391c2cbf8f3b92baf7bdc4147eb2504049f",
        ("0ebbaf91cac94fcd42f3f8cd98eab5a9c95eb4102b3534c68c90bcaf2b119499",
         "9de16fbc3572266a8633a46d36b2102a3c9f059ac349a7826cc364d1464544ee")),
    ("solid", _TERMINUS, "solid", _TERMINUS): (
        2, "debug_console", "1cb8e612a6ff9d0fec482f496244a974ef8e7f5e7624a8d34806d07a5b7ad668",
        (16, 230, 330, 264), "0a16a68afe84d399bbc2c448d681147dd4215e310405994da405d17cd1a9533a",
        ("69b6fb286050ef8b54ea8e7fa12035eb0fa2eb2da6a63e8b7d25938f84a95c6d",
         "faaaf7dbc073ee09659286c0ea2753afadf347674e9b455468a93f2894770a69")),
}


def _require(condition, reason):
    if not condition:
        raise ReplayError(_RULE, reason)


def check_input_frame(evidence, rgb, *, playable=True, character=0):
    environment = getattr(evidence, "environment", None)
    _require(type(environment) is dict
             and environment.get("input_preflight") == "iv-x11-input/1",
             "unsupported input preflight")
    doc = getattr(evidence, "observation", None)
    _require(type(doc) is dict, "missing or malformed observation")
    row = getattr(evidence, "row", None)
    try:
        check_input(doc.get("input_preflight"), row, rgb)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReplayError(_RULE, "missing or inconsistent X11 preflight") from exc
    # Linux uses the input-preflight branch of AL-SCR-01. An explicit
    # incompatible signal is never overridden by an image match.
    external = doc.get("external_values")
    _require(type(external) is dict, "missing or malformed external values")
    if "screen_playable" in external:
        _require(external["screen_playable"] is playable, "conflicting or unknown external screen")
    obs = doc.get("offline_candidates")
    _require(type(obs) is dict, "missing or malformed offline candidates")
    _require(type(external.get("player_character_id")) is int
             and external["player_character_id"] == character
             and type(obs.get("hud")) is dict and type(obs["hud"].get("character")) is int
             and obs["hud"]["character"] == character, "unverified character layout")
    for key, expected in (("paused", not playable), ("player_dead", False), ("hud_visible", True),
                          ("controls_enabled", True), ("accepts_controls", True)):
        _require(obs.get(key) is expected, f"input veto or missing observation: {key}")


def screen_source(entry):
    _require(len(entry) == 1, "mixed material")
    texture, = entry
    if texture["kind"] != "upload":
        return texture["kind"]
    _require(len(texture["paths"]) == 1, "ambiguous upload")
    return texture["paths"][0]


def check_layout(materials, floor, *, snapshot=None, trace=None):
    _require("colorize_in" not in floor, "tinted floor outside the plain world layout")
    if snapshot is not None and trace is not None:
        volley = effect_volleys.match(trace, snapshot, materials)
        if volley:
            _require(floor.get("status") == "matched" and floor.get("water_transfer") is None
                     and floor.get("draw") == (5 if volley.lane == "indicator" else 4),
                     "unverified effect volley floor")
            return volley.layout
    if floor.get("draw") == 5:
        _require(snapshot is not None and trace is not None and floor.get("status") == "matched"
                 and floor.get("water_transfer") is None, "unverified lit floor")
        target_templates.match(trace, snapshot, materials)
        return target_templates.LAYOUT
    # A shared upload is acceptable only as an appearance, paired with its
    # preceding body. Never select one of its three filenames as an identity.
    names = [None if entry == SPARK else screen_source(entry) for entry in materials["draws"]]
    grade = len(names) - len(HUD) - 2
    _require(floor["status"] == "matched" and floor["draw"] == 4 and not floor.get("water_transfer")
             and grade > 8 and tuple(names[grade:]) == ("render_target", *HUD, "render_target"),
             "unverified floor, HUD sequence or additional overlay")
    rays = 0
    if names[grade - 3:grade] == [_RAY, _RAY2, _RAY]:
        rays = 3
    elif names[grade - 5:grade] == [_RAY2, _RAY, _RAY2, _RAY, _RAY2]:
        rays = 5
    light = grade - rays - 1
    _require(names[:2] == ["gfx/shadow.png", "solid"]
             and names[2] and re.fullmatch(r"gfx/overlays/basement/1x(?:1_overlay_[1-5]|2_overlay_[45])\.png", names[2])
             and names[3:5] == ["gfx/backdrop/light_gradient.png", "floor_surface"]
             and names[light] == "render_target"
             and names[5:light].count("render_target") == 1
             and names.count(PLAYER) == names.count("wall_surface_candidate") == 1,
             "unsupported world composition")
    shadow = names.index("render_target", 5)
    player = names.index(PLAYER)
    _require(names[shadow - 1] in ("gfx/backdrop/shading.png", "gfx/backdrop/shading_1x2.png")
             and shadow < player < light, "unsupported world layer order")
    if (grade, shadow, player) == (15, 10, 13) and names[12] is None:
        _require(snapshot is not None and trace is not None
                 and bomb_phases.match(trace, snapshot, materials) is not None,
                 "unverified isolated bomb and spark layers")
        return grade, shadow, player
    if (grade, shadow, player) == (14, 10, 12) and names[11] == "gfx/bosses/afterbirth/littlehorn_orange.png":
        _require(snapshot is not None and trace is not None
                 and bomb_phases.match_single(trace, snapshot, materials) is not None,
                 "unverified isolated single bomb layer")
        return grade, shadow, player
    if (grade, shadow, player) == (14, 10, 12) and names[11] == landing_templates.LEG:
        _require(snapshot is not None and trace is not None, "missing stomp evidence")
        landing_templates.match(trace, snapshot, materials)
        return grade, shadow, player
    if (grade, shadow, player) == (14, 10, 12) and names[11] in bed_templates.SHEETS:
        _require(snapshot is not None and trace is not None, "missing furniture evidence")
        bed_templates.match(trace, snapshot, materials)
        return grade, shadow, player
    if (grade, shadow, player) == (14, 10, 12) and names[11] == BOMB:
        _require(snapshot is not None and trace is not None
                 and bomb_absence.match(trace, snapshot, materials) is not None,
                 "unverified transparent bomb layer")
        return grade, shadow, player
    for n in (*range(5, shadow - 1), *range(shadow + 1, light)):
        name = names[n]
        if name is None or name == BOMB:
            start = n - (name is None)
            _require(shadow < start and names[start:start + 2] == [BOMB, None],
                     "unpaired spark appearance")
            continue
        _require(name in FORMS or (name in _TINY and None in names) or re.fullmatch(
            r"gfx/items/collectibles/collectibles_[0-9]{3}_[a-z0-9_]+\.png", name),
            "unverified world material")
    if None in names:
        _require(snapshot is not None and trace is not None, "missing spark evidence")
        _spark_pairs(snapshot, trace, materials)
    return grade, shadow, player


def _lighting(trace, draws, grade, player, lights, *, map_icon=False):
    copies = [n for n in range(player + 1, grade)
              if draws[n]["samplers"].get("0", {}).get("texture") == lights]
    _require(len(copies) == 1, "unexpected screen transfer")
    transfer, = copies
    rays = grade - transfer - 1
    single = (grade, player, transfer) == (14, 12, 13) and bomb_phases.single_material(draws)
    if (rays or single or draws[2]["samplers"].get("0", {}).get("rgba_sha256") in _LIGHT_OVERLAYS
            or any(d["samplers"].get("0", {}).get("rgba_sha256") == _SPARK_UPLOAD[2]
                   for d in draws[5:transfer])):
        try:
            sig = draw_signatures(trace, draws)
            signature = digest(canonical(sig[1:4] + sig[transfer:grade]))
        except ValueError as exc:
            raise ReplayError(_RULE, "invalid foreground lighting") from exc
        if map_icon:
            _require(rays == 3 and signature == "6f472950b1eb76b4a7d4ab5422e0823a59a7084e3be39efd0e0e786f0148531d",
                     "unverified map-room foreground lighting")
        elif single or ((grade, player, transfer) == (15, 13, 14)
              and draws[12]["samplers"].get("0", {}).get("rgba_sha256") == _SPARK_UPLOAD[2]):
            _require(bomb_phases.measured_stack(sig) is not None, "unverified bomb foreground lighting")
        elif signature == "8a52514743958c9fff5155efd03df39ef25a0401f638e51a51ff7b1c7dfd14db":
            _require((grade, player, transfer) == (13, 10, 12)
                     and digest(canonical(sig)) == pure_volleys.SINGLE_STACK,
                     "unverified single-door foreground lighting")
        else:
            _require(signature in _LIGHTING.get(rays, ()), "unverified foreground lighting")
    return transfer


def _spark_pairs(snapshot, trace, materials):
    """Bind each shared appearance to two adjoining quads of one recorded source."""
    pairs = [n - 1 for n, layer in enumerate(materials["draws"]) if layer == SPARK]
    if not pairs:
        return
    _require(len(pairs) <= 9, "unsupported spark count")
    draws, groups = snapshot["draws"], snapshot["draw_groups"]
    arrays = [data[2] for kind, data in records(trace) if kind == "draw"]
    seen = set()
    for n in pairs:
        owners = [g for g in groups if any(r["draw"] in (n, n + 1) for r in g["ranges"])]
        _require(len(owners) == 1 and spans(owners[0]) == ((n, 0, 2), (n + 1, 0, 2)),
                 "missing joint spark source")
        owner = owners[0]["source"]
        _require(type(owner) is int and 1 < owner <= 4096 and owner not in seen
                 and owners[0]["id"] == f"entity-{owner}", "ambiguous spark owner")
        seen.add(owner)
        for draw, expected in ((n, _BODY_UPLOAD), (n + 1, _SPARK_UPLOAD)):
            sampler = draws[draw]["samplers"].get("0", {})
            _require(draws[draw]["triangles"] == 2
                     and (sampler.get("width"), sampler.get("height"), sampler.get("rgba_sha256")) == expected,
                     "unverified spark upload")
            xy = rectangles(arrays[draw].get(0), 3, (2, 2))
            uv = rectangles(arrays[draw].get(2), 2, expected[:2])
            tint = arrays[draw].get(3)
            _require(tint == (4, 0x1406, 0, struct.pack("<4f", 137.125, owner, .625, 0.) * 6)
                     and len(xy) == len(uv) == 1, "unverified spark projection")
            x, y, r, b = xy[0]
            if draw == n:
                _require((r - x, b - y) == (64, 64) and uv[0] == (0, 0, 32, 32),
                         "unsupported spark body")
                anchor = x - 22, y - 20, r - 22, b - 20
            else:
                _require(xy[0] == anchor and uv[0] in ((0, 0, 32, 32), (32, 0, 64, 32), (0, 32, 32, 64)),
                         "displaced spark or unsupported crop")


def map_room_layers(snapshot, trace, materials):
    """Check all producers in the measured map-icon stack after its IVG1 signature."""
    expected = (
        "gfx/shadow.png", "solid", "gfx/overlays/basement/1x1_overlay_5.png",
        "gfx/backdrop/light_gradient.png", "floor_surface", "gfx/grid/props_01_basement.png",
        "wall_surface_candidate", "gfx/grid/door_01_normaldoor.png", "gfx/backdrop/shading.png",
        "render_target", "gfx/bulletatlas.png", BOMB, None, PLAYER, "render_target",
        _RAY, _RAY2, _RAY, "render_target", *HUD[:2], "gfx/ui/mapitemicons.png", *HUD[2:],
        "render_target",
    )
    layers = materials["draws"]
    _require(len(snapshot["draws"]) == len(layers) == len(expected)
             and tuple(None if row == SPARK else screen_source(row) for row in layers) == expected,
             "unexpected map-room materials")
    _spark_pairs(snapshot, trace, materials)
    check_geometry(trace, snapshot["draws"], 18, 9, 13, map_icon=True)


def map_room_hud(snapshot, trace, floor, materials):
    """Identify the single measured HUD with the extra minimap icon and hidden heart."""
    draws = snapshot["draws"]
    if len(draws) != 31:
        return False
    try:
        if digest(canonical(draw_signatures(trace, draws))) != MAP_ROOM:
            return False
    except ValueError as exc:
        raise ReplayError(_RULE, "invalid map-room HUD presentation") from exc
    _require(floor["status"] == "matched" and floor["draw"] == 4 and not floor.get("water_transfer"),
             "unverified map-room floor")
    map_room_layers(snapshot, trace, materials)
    return True


@dataclass(frozen=True, slots=True)
class _TintedHUD:
    grade: int
    player: int
    map_icon: bool
    contributions: str


def tinted_hud(snapshot, trace, floor, materials, *, tables=None):
    """Recognize an exact calibrated world and plain-heart HUD after the screen gate."""
    if tables is None:
        tables = screen_calibration.load_all()
    draws = snapshot["draws"]
    measured = tinted_screen.match(trace, draws, floor, materials, tables=tables)
    if measured is None:
        return None
    tint, contributions = measured
    # Only draw 2 may have multiple equal-pixel paths. The full set is
    # included in the matched bindings, without choosing a canonical name.
    names = [None if n == 2 else screen_source(row) for n, row in enumerate(materials["draws"])]
    shadow = names.index("render_target")
    player = names.index(PLAYER)
    icon = "gfx/ui/mapitemicons.png"
    map_icon = icon in names
    hud = [*HUD[:2], *([icon] if map_icon else []), *HUD[2:]]
    grade = len(draws) - len(hud) - 2
    groups = [g for g in snapshot["draw_groups"] if g["source"] == 1]
    _require(len(groups) == 1 and groups[0]["id"] == "entity-1"
             and spans(groups[0]) == ((player, 0, 4),) and draws[player]["triangles"] == 4
             and names[grade:] == ["render_target", *hud, "render_target"]
             and draws[5]["triangles"] == 8 and draws[-2]["triangles"] == 6,
             "unexpected tinted player or HUD")
    check_geometry(trace, draws, grade, shadow, player, map_icon=map_icon, tint=tint)
    return _TintedHUD(grade, player, map_icon, contributions)


# World-to-HUD transfer before the HUD draws. Only two of the measured
# three-wall stacks use non-identity colour, amount, brightness or contrast.
_SCROLL_GRADES = {
    "29f70471a3d3999da20ca8892c003e857377c914146addcca4bea86a7a8552dd":
        ((1., -.95, -.95, 1.), .04, 0., 1.03),
    "eb049367ed15e07b016cdac52e11dedcbcf0337210378b9cf452a0904282fbc7":
        ((-1.2, -.8, 0., 1.), -.15, -.03, 1.),
}


@dataclass(frozen=True, slots=True)
class _BackgroundHUD:
    stack: str
    contributions: str
    grade: int
    player: int
    floor: int
    light: int
    surfaces: tuple[int, ...]
    map_icon: bool
    question: bool
    hidden: bool
    hud_masks: str | None = None
    extras: tuple[int, ...] = ()
    solids: tuple[int, ...] = ()


def background_hud(snapshot, trace, floor, materials, *, tables=None):
    """Verify single-player background controls independently of the requested curse."""
    if tables is None:
        tables = screen_calibration.load_all()
    draws = snapshot["draws"]
    matched = screen_calibration.background(
        trace, draws, floor, materials, tables=tables)
    if matched is None:
        return None
    stack, expected, hud_masks = matched
    # The light overlay can be untextured or have two equal-pixel aliases.
    # Neither selects a floor theme. The complete set is pinned by match().
    names = [None if i == 2 and layer[0]["kind"] == "upload" else screen_source(layer)
             for i, layer in enumerate(materials["draws"])]
    shadow, light, grade, final = [i for i, name in enumerate(names) if name == "render_target"]
    player = names.index(PLAYER)
    icon = "gfx/ui/mapitemicons.png"
    question_mark = "gfx/ui/minimap_questionmark.png"
    question = names[grade + 2] == question_mark
    map_icon = icon in names
    hidden = draws[-2]["triangles"] == 2
    hud = [HUD[0], question_mark if question else HUD[1], *([icon] if map_icon else []), *HUD[2:]]
    _require(floor["status"] == "matched" and floor["draw"] in (4, 5) and not floor.get("water_transfer")
             and names[floor["draw"]] == "floor_surface" and names.count(PLAYER) == 1
             and floor["draw"] < shadow < player < light < grade and final == len(names) - 1
             and names[grade+1:final] == hud and draws[-2]["triangles"] in (2, 6)
             and (not (question or hidden) or map_icon), "unexpected background HUD")
    _require(type(snapshot.get("draw_groups")) is list, "missing background groups")
    groups = [g for g in snapshot["draw_groups"] if any(n == player for n, _, _ in checked_spans(g, "background"))
              or g["source"] == 1]
    _require(matches_json(groups, [{"id": "entity-1", "source": 1, "ranges": [
        {"draw": player, "first": 0, "count": 4, "shaders": list(SPRITE_SHADER)}]}])
        and draws[player]["triangles"] == 4, "unverified background player")
    surfaces = tuple(i for i, name in enumerate(names[:grade]) if name in (
        None, "gfx/backdrop/white_overlay.png", "gfx/backdrop/water.png", "gfx/backdrop/shading.png"))
    extras = solids = ()
    if stack in tables["scroll"]:
        # Only an exact full-stack match may introduce the extra world layers.
        # The two solid quads in a narrow room can both be invisible. Retain
        # their zero masks and test each visible wall strip independently.
        boundary = walls.inspect_walls(trace, draws, floor, materials)
        _require(map_icon and floor["draw"] == 4 and matches_json(draws, draw_groups(trace))
                 and boundary["status"] == "candidate" and boundary["reason"] == scroll_walls.REASON
                 and len(boundary["walls"]) == 3, "unverified scrolling presentation")
        wall = boundary["walls"][0]["draw"]
        effects = ("gfx/backdrop/water_blood.png", "gfx/backdrop/8bitclouds_64.png")
        extras = tuple(n for n in range(floor["draw"] + 1, grade)
                       if n == wall or names[n] == "solid" or names[n] in effects)
        solids = tuple(n for n in extras if names[n] == "solid")
        surfaces += tuple(n for n in extras if names[n] in effects)
    proof = _BackgroundHUD(stack, expected, grade, player, floor["draw"], light,
                           surfaces, map_icon, question, hidden, hud_masks, extras, solids)
    check_geometry(trace, draws, grade, shadow, player, map_icon=map_icon, background=proof)
    return proof


def _projection(number, surface, light, grade, final, pid, state, transform, position, vertices):
    """Check a plain producer, HUD layer or transfer against its own render state."""
    size = (427, 240) if number < surface else (854, 480)
    blend = (1, 771, 1, 771)
    if number in (1, surface, grade, final):
        blend = (1, 0, 1, 0)
    elif number == 2 or light < number < grade:
        blend = (1, 1, 1, 1)
    elif number == light:
        blend = (774, 771, 772, 771)
    swap = number == final
    expected = (int(not swap), 0, 0, *size, *blend, 1029 if swap else 1028, 516, 516, 1, 1, 1, 1, 1)
    _require(state[1:] == expected and transform == (pid, FLOOR_SWAP_TRANSFORM if swap else FLOOR_ROOM_TRANSFORM),
             "unverified screen projection")
    if number in (grade, final):
        # inspect_floor checks both full-viewport copies including UV and Z.
        return
    _require(position is not None and position[:3] == (3, 0x1406, 0)
             and len(position[3]) == vertices * 12, "unverified screen projection")
    xyz = np.frombuffer(position[3], "<f4").reshape(vertices, 3)
    _require(np.isfinite(xyz).all() and np.all(np.abs(xyz[:, 2].astype(float) * FLOOR_ROOM_TRANSFORM[10]) <= 1),
             "unverified screen projection")


def _plain_tint(data, vertices):
    """Allow neutral vertices and the capture channel's zero-weight markers only."""
    _require(data is not None and data[:3] == (4, 0x1406, 0) and len(data[3]) == vertices * 16,
             "nonstandard screen attribute: ColorizeIn")
    for r, source, b, weight in struct.iter_unpack("<4f", data[3]):
        _require(weight == 0 and ((r, source, b) == (0., 0., 0.)
                                  or r == 137.125 and b == .625 and 1 <= source <= 5120
                                  and source.is_integer()), "nonstandard screen attribute: ColorizeIn")


def check_geometry(trace, draws, grade, shadow, player, *, map_icon=False, tint=None, background=None):
    """Verify layer destinations and the unmodified final copy, down to vertex attributes."""
    programs = {}
    volley = effect_volleys.find(trace, draws) if background is None else None
    if volley:
        _require(not map_icon and tint is None and (grade, shadow, player) == volley.layout,
                 "inconsistent effect volley layout")
    lit = (volley.lane == "indicator" if volley else
           background is None and (grade, shadow, player) == target_templates.LAYOUT)
    surface = background.floor if background else 5 if lit else 4
    world, hud = draws[surface]["target"], draws[grade]["target"]
    lights, shadows = draws[1]["target"], draws[0]["target"]
    _require(len({0, world, hud, lights, shadows}) == 5, "overlapping render targets")
    if background:
        light = background.light
    elif lit:
        _require(not map_icon, "unverified target HUD")
        if not volley:
            target_templates.stack(trace, draws)
        light = grade - 1
    else:
        light = _lighting(trace, draws, grade, player, lights, map_icon=map_icon)
    final = grade + 11 + int(map_icon)
    sources = {shadow: shadows, light: lights, grade: world, final: hud}
    number = -1
    transform = state = None
    for kind, args in records(trace):
        if kind == "program":
            pid, shaders, attrs = args
            _require(pid not in programs and tuple(s for s, _ in shaders) == (0x8B31, 0x8B30)
                     and len(dict(attrs)) == len({name for _, name in attrs}) == len(attrs),
                     "ambiguous screen program")
            programs[pid] = tuple(digest(raw) for _, raw in shaders), {v: k for k, v in attrs}
        elif kind == "state":
            state, transform = args, None
        elif kind == "uniform" and args[2] == b"Transform":
            _require(args[1] == 0x8B5C and transform is None, "ambiguous screen transform")
            transform = args[0], struct.unpack("<16f", args[3])
        elif kind == "draw":
            number += 1
            pid, vertices, arrays = args
            shader, slots = programs[pid]
            entry = draws[number]
            # Keep IVG1 draw addresses intact. Only the logical HUD slot
            # index skips the extra icon between minimap and resource bar.
            icon = map_icon and number == grade + 3
            slot = number - grade - 1 - int(map_icon and number > grade + 3)
            expected = SPRITE_SHADER
            question = background and background.question and slot == 1
            if number == 1 or (background and (number in background.solids or
                                               number == 2 and number not in background.surfaces)):
                expected = SOLID_SHADER
            elif (number in (2, shadow - 1) or (number == 5 and tint is not None)
                  or (background and number in background.surfaces) or (not question and slot in (1, 3, 5, 7))):
                expected = SURFACE_SHADER
            elif number == grade:
                expected = FLOOR_COLORGRADE
            elif number == final:
                expected = FLOOR_GAMMA
            target = (shadows if number == 0 else lights if number < surface else world if number < grade
                      else hud if slot < 10 else 0)
            _require(shader == expected and entry["target"] == target and state[0] == target,
                     "unverified screen shader or destination")
            if number in sources:
                _require(entry["samplers"]["0"]["texture"] == sources[number] and vertices == 6,
                         "unexpected screen transfer")
            producer = number != player and number < grade
            # Only these paths already bind the complete variable world stack,
            # including the special floor tint or additional light producer.
            if producer and (background is not None or tint is not None or lit):
                continue
            _projection(number, surface, light, grade, final, pid, state, transform,
                        arrays.get(slots.get(b"Position")), vertices)

            def constant(name, values, arrays=arrays, slots=slots, vertices=vertices):
                data = arrays.get(slots.get(name))
                _require(data == (len(values), 0x1406, 0, struct.pack(f"<{len(values)}f", *values) * vertices),
                         "nonstandard screen attribute: " + name.decode("ascii"))

            if shader == FLOOR_GAMMA:
                constant(b"Exposure", (1.,))
                constant(b"Gamma", (1.,))
                continue
            if shader == FLOOR_COLORGRADE:
                color, amount = tint if tint is not None else (_WHITE, 0.)
                brightness, contrast = 0., 1.
                if background and background.extras and background.stack in _SCROLL_GRADES:
                    color, amount, brightness, contrast = _SCROLL_GRADES[background.stack]
                constant(b"Color", color)
                constant(b"Amount", (amount,))
                constant(b"Brightness", (brightness,))
                constant(b"Contrast", (contrast,))
                continue
            if shader == SPRITE_SHADER:
                constant(b"PixelationAmount", (0.,))
                constant(b"ClipPlane", (0.,) * 3)
                if number < grade:
                    _plain_tint(arrays.get(slots.get(b"ColorizeIn")), vertices)
                else:
                    constant(b"ColorizeIn", (0.,) * 4)
                # The measured pools precede the wall and use non-white RGBA
                # and RGB offsets. Only the pinned palettes vary here.
                try:
                    pool = number == 5 and creep_edits.measured_pool_colors(
                        entry["samplers"], slots, arrays, vertices)
                except ValueError as exc:
                    raise ReplayError(_RULE, "unverified pool color") from exc
                if not pool and (not producer or number <= shadow):
                    constant(b"ColorOffsetIn", (0.,) * 3)
                    if surface <= number < shadow:
                        constant(b"Color", _WHITE)
            if producer:
                continue
            constant(b"Color", _WHITE)
            xy = rectangles(arrays.get(slots.get(b"Position")), 3, (2, 2))
            if number == player:
                uv = rectangles(arrays.get(slots.get(b"TexCoord")), 2, (512, 512))
                _require(uv == [(0, 32, 32, 64), (0, 0, 32, 32)] and len(xy) == 2,
                         "unsupported player layers")
                x, y, r, b = xy[0]
                _require((r - x, b - y) == (64, 64) and xy[1] == (x, y - 20, r, b - 20)
                         and 0 <= x and r <= 854 and y >= 20 and b <= 480, "unsupported player pose")
            elif icon:
                _require(xy == [(768, 126, 800, 158)], "displaced map icon")
            elif question:
                _require(xy == [(710, 48, 774, 112)], "displaced minimap question mark")
            elif slot in _HUD_XY:
                _require(xy == _HUD_XY[slot], "displaced HUD layer")
            elif slot in (3, 5, 7):
                top = 92 + (slot - 3) * 12
                _require(len(xy) == 2 and all(66 <= l < r <= 118 and t == top and b == top + 30
                                              for l, t, r, b in xy), "unexpected counter geometry")


def _prove(evidence, replay, trace, floor, materials, numbers, hearts):
    check_input_frame(evidence, replay.model_rgb)
    _require(numbers.keys() == {"coins", "bombs", "keys"}
             and all(d["status"] == "matched" for d in numbers.values()),
             "unverified visible counters")
    _require(hearts["status"] == "candidate" and hearts["tiles"], "unverified heart atlas")
    grade, shadow, player = check_layout(materials, floor, snapshot=evidence.snapshot, trace=trace)
    draws = evidence.snapshot["draws"]
    check_geometry(trace, draws, grade, shadow, player)
    _require({t["draw"] for t in hearts["tiles"]} == {grade + 10}, "unexpected health layer")
    required = (4, 5, player - 1) if floor.get("draw") == 5 else (4,)
    return _contributions(replay, draws, (*required, player, grade + 3, grade + 5, grade + 7, grade + 10))


def _contributions(replay, draws, layers):
    pixels = {}
    for n in layers:
        _require(0 < draws[n]["triangles"] <= 128 and draws[n]["triangles"] % 2 == 0,
                 "unpaired screen primitives")
        for first in range(0, draws[n]["triangles"], 2):
            key = primitive_id(n, first, 2)
            _, mask = replay.ablate_primitives(key)
            pixels[key] = int(mask.sum())
            _require(pixels[key] > 0, "required world or HUD layer did not reach the screen")
    return pixels


def trinket_stack(trace, draws):
    """Recognize a measured stack, including the entire player and HUD prefix."""
    if len(draws) not in (26, 27, 28, 29, 30, 31):
        return False
    try:
        allowed = TRINKET_LAYOUTS if len(draws) < 28 else TRINKET_PAIRS
        return digest(canonical(draw_signatures(trace, draws))) in allowed
    except ValueError as exc:
        raise ReplayError(_RULE, "invalid trinket presentation") from exc


def trinket_background(materials, floor, regions=()):
    """Check the layers behind an already verified trinket stack.

    The bound signatures include the full stack, transfers and all vertices.
    A consumer of a plain crop may reuse the prefix only when both slot layers
    are entirely outside that crop.
    """
    layers = materials["draws"]
    dual = len(layers) >= 28
    for x, y, r, b in regions:
        _require(r <= 88 or x >= 156 or b <= 392 or y >= 460, "trinket intersects a plain crop")
        if dual:
            _require(r <= 40 or x >= 108 or b <= 344 or y >= 412, "back trinket intersects a plain crop")
    prefix = layers[:24]
    if dual:
        _require(tuple(map(screen_source, layers[11:14])) == (
            PLAYER, "gfx/characters/costumes/costume_139_momspurse.png", PLAYER),
            "unverified player costume stack")
        # Check the unchanged prefix and HUD around the three bound player
        # quads. All consumers receive the original draw numbers.
        prefix = layers[:12] + layers[14:26]
    layout = check_layout({"draws": prefix + layers[-1:]}, floor)
    _require(layout == (13, 10, 11), "unexpected world behind trinket")
    return (15, 10, 11) if dual else layout


def mixed_layers(evidence, floor, layers, entry):
    """Check aliases only for on-screen appearance, without choosing an identity."""
    surface, players, grade, heart, shared = entry
    draws = evidence.snapshot["draws"]
    _require(len(layers) == len(draws), "incomplete mixed presentation")
    aliases = {players[0]: _BAG}
    if shared:
        aliases[2] = _LIGHT
    for n, layer in enumerate(layers):
        if n not in aliases:
            _require(screen_source(layer) != "unmapped", "unmapped mixed material")
            continue
        width, height, sha, paths = aliases[n]
        sampler = draws[n]["samplers"].get("0", {})
        _require(layer == [{"kind": "upload", "paths": paths, "unit": "0"}]
                 and (sampler.get("width"), sampler.get("height"), sampler.get("rgba_sha256"))
                 == (width, height, sha), "unverified shared appearance")
    groups = [g for g in evidence.snapshot["draw_groups"] if g["source"] == 1]
    _require(len(groups) == 1 and groups[0]["id"] == "entity-1"
             and spans(groups[0]) == tuple((n, 0, 2) for n in players)
             and all(draws[n]["triangles"] == 2 for n in players)
             and screen_source(layers[players[1]]) == PLAYER
             and (len(players) == 2 or screen_source(layers[players[2]]) ==
                  "gfx/characters/costumes/costume_251_starterdeck.png"), "unverified mixed player")
    outline = [{"x": x / 854, "y": y / 480} for x, y in ((89, 58), (765, 58), (765, 422), (89, 422))]
    _require(screen_source(layers[surface]) == "floor_surface"
             and floor.get("floor_outline") == outline
             and floor.get("floor_box") == {"x_min": 89 / 854, "x_max": 765 / 854,
                                            "y_min": 58 / 480, "y_max": 422 / 480},
             "unexpected mixed floor projection")
    hud = list(HUD)
    if heart == grade + 11:
        hud.insert(2, "gfx/ui/mapitemicons.png")
    _require(list(map(screen_source, layers[grade + 1:heart + 1])) == hud,
             "unexpected mixed HUD structure")


def _variant(evidence, replay, trace, floor, materials, numbers, hearts):
    draws = evidence.snapshot["draws"]
    if len(draws) not in (26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 40, 41, 42, 44):
        return None
    try:
        signature = digest(canonical(draw_signatures(trace, draws)))
        entry = VARIANTS.get(signature)
    except ValueError as exc:
        raise ReplayError(_RULE, "invalid character presentation") from exc
    mixed = MIXED.get(signature)
    surface = 4
    if mixed is not None:
        mixed_layers(evidence, floor, materials["draws"], mixed)
        surface, players, grade, heart, _ = mixed
        character = 0
    elif entry is None:
        return None
    else:
        character, players, grade, heart = entry
    check_input_frame(evidence, replay.model_rgb, character=character)
    if signature in (MAP_ROOM, _TALL_ROOM, _BOSS_ROOM):
        groups = [g for g in evidence.snapshot["draw_groups"] if g["source"] == 1]
        hud = list(HUD)
        if signature == MAP_ROOM:
            hud.insert(2, "gfx/ui/mapitemicons.png")
            map_room_layers(evidence.snapshot, trace, materials)
        _require(len(groups) == 1 and spans(groups[0]) == ((players[0], 0, 4),)
                 and screen_source(materials["draws"][players[0]]) == PLAYER
                 and list(map(screen_source, materials["draws"][grade + 1:heart + 1])) == hud,
                 "unverified room player or HUD")
        if signature == _BOSS_ROOM:
            _require(screen_source(materials["draws"][heart + 1]) == "gfx/ui/ui_bosshealthbar_mini.png",
                     "unverified boss overlay")
    _require(floor["status"] == "matched" and floor["draw"] == surface and not floor.get("water_transfer")
             and len(materials["draws"]) == len(draws)
             and screen_source(materials["draws"][grade]) == "render_target"
             and screen_source(materials["draws"][heart]) == _HEALTH
             and screen_source(materials["draws"][-1]) == "render_target"
             and all(source["kind"] != "unmapped" for row in materials["draws"] for source in row),
             "unresolved character presentation")
    states = dict.fromkeys(("coins", "keys", "bombs"), "matched")
    extra = {18: "soul_charges", 36: "blood_charges", 25: "poop_mana"}.get(character)
    if extra:
        states["character_specific." + extra] = "matched"
    if character == 25:
        states["bombs"] = "not_applicable"
    _require({k: v["status"] for k, v in numbers.items()} == states, "unverified visible counters")
    _require(hearts["status"] == "candidate" and len(hearts["tiles"]) * 2 == draws[heart]["triangles"]
             and {t["draw"] for t in hearts["tiles"]} == {heart}
             and sorted(t["first"] for t in hearts["tiles"]) == list(range(0, draws[heart]["triangles"], 2)),
             "unverified heart atlas")
    trinkets = signature in TRINKET_LAYOUTS or signature in TRINKET_PAIRS
    end = len(draws) - 1 if trinkets or signature == _BOSS_ROOM else heart + 1 + (character == 25)
    # The first two HUD draws are the minimap. A map item icon, if present,
    # immediately follows them and must reach the screen too.
    return _contributions(replay, draws, (surface, *players, *range(grade + 3, end)))


def _background_pixels(replay, draws, layout, hearts):
    draw = len(draws) - 2
    if layout.hidden:
        expected = [("CurseHeart", [104, 16, 168, 80])]
    else:
        expected = [("RedHeartFull", [x, 32, x + 32, 64]) for x in (168, 144, 120)]
    _require(hearts["status"] == "candidate" and matches_json(hearts["tiles"], [
        {"animations": [animation], "box_px": box, "draw": draw, "first": 2*i}
        for i, (animation, box) in enumerate(expected)]), "unverified background health layers")
    hud = range(layout.grade + 1, draw + 1)
    pairs = (2, layout.floor, *layout.extras, layout.player, *hud)
    groups = ((f"draw-{layout.player}", (layout.player,)), ("hud", hud))
    return screen_calibration.contributions(replay, draws, pairs, groups, layout.contributions)


_CUTSCENE = {
    8: (8, "4f654b8f97d10e58270e15566ec23c8780b3af2b83e5a02fa4d69096d1c06b79",
        "24bc8f3e8986f37279b47d4d1560c2d9bd87d6d8f9aae84947c113011e42e8a0"),
    9: (14, "60df2fecdb8719a0d56ac8f4194be2f6f7e05a35321711a5cee84358981ea6a0",
        "48bca18451a94c522728cc3b1128ee953770468d97d5f9909937da4ebba633a8"),
}


def _cutscene(evidence, replay, trace, materials, obs):
    """Check the full-screen illustration, including the final compositing pass."""
    from ..replay.validation import effect_mask

    check_input_frame(evidence, replay.model_rgb, playable=False)
    event = obs["impact"]
    try:
        impact.check_observation(obs, event)
    except ValueError as exc:
        raise ReplayError(_RULE, "unconfirmed cutscene presentation") from exc
    draws, layers = evidence.snapshot["draws"], materials["draws"]
    count, signature, mask_sha = _CUTSCENE[event]
    _require(len(draws) == len(layers) == 27 and draws[25]["triangles"] == count
             and screen_source(layers[25]) == "gfx/ui/giantbook/giantbook_superbum.png"
             and screen_source(layers[26]) == "render_target", "unknown cutscene composition")
    try:
        actual = digest(canonical(draw_signatures(trace, draws)[25:]))
    except ValueError as exc:
        raise ReplayError(_RULE, "unverified cutscene draws") from exc
    _require(actual == signature and digest(replay.model_rgb) == impact.CUTSCENE_RGB[event],
             "unverified visible cutscene")
    keys = [primitive_id(25, first, 2) for first in range(0, count, 2)]
    mask = effect_mask(replay.ablate_primitives(*keys), "cutscene")
    _require(digest(mask.tobytes()) == mask_sha, "unverified cutscene contribution")
    return False, "full_screen_cutscene", {"draw-25": int(mask.sum())}


def _decision(evidence, replay, trace, floor, materials, numbers, hearts, *, tables=None, digits=None):
    if tables is None:
        tables = screen_calibration.load_all()
    document = getattr(evidence, "observation", None)
    _require(type(document) is dict, "missing or malformed observation")
    obs = document.get("offline_candidates")
    _require(type(obs) is dict, "missing or malformed offline candidates")
    if type(obs.get("impact")) is int and obs["impact"] in impact.FROZEN:
        return _cutscene(evidence, replay, trace, materials, obs)
    if "impact" in obs:
        check_input_frame(evidence, replay.model_rgb)
        try:
            impact.check_observation(obs, obs["impact"])
        except ValueError as exc:
            raise ReplayError(_RULE, "unconfirmed impact presentation") from exc
        return True, "focused_impact_hud", impact_screen.prove(
            evidence.snapshot, replay, trace, materials, hearts, obs, digits)
    if "overlay" not in obs:
        tint = tinted_hud(evidence.snapshot, trace, floor, materials, tables=tables)
        background = (None if tint else background_hud(
            evidence.snapshot, trace, floor, materials, tables=tables))
        if tint or background:
            check_input_frame(evidence, replay.model_rgb)
            draws = evidence.snapshot["draws"]
            _require(numbers.keys() == {"coins", "bombs", "keys"}
                     and all(d["status"] == "matched" for d in numbers.values()),
                     "unverified visible counters")
            if background:
                return True, "focused_background_hud", _background_pixels(replay, draws, background, hearts)
            _require(hearts["status"] == "candidate" and [
                (t["draw"], t["first"]) for t in hearts["tiles"]] == [(len(draws)-2, n) for n in (0, 2, 4)],
                "unverified tinted heart inventory")
            return True, "focused_tinted_hud", tinted_screen.contributions(
                replay, draws, tint.grade, tint.player, tint.contributions)
        measured = _variant(evidence, replay, trace, floor, materials, numbers, hearts)
        if measured is not None:
            return True, "focused_character_hud", measured
        return True, "focused_plain_hud", _prove(
            evidence, replay, trace, floor, materials, numbers, hearts)
    check_input_frame(evidence, replay.model_rgb, playable=False)
    draws, layers = evidence.snapshot["draws"], materials["draws"]
    _require(len(draws) == len(layers) and len(draws) in (29, 31),
             "unknown frozen presentation")
    template = _OVERLAYS.get(tuple(screen_source(entry) for entry in layers[24:-1]))
    _require(template is not None, "unrecognized overlay materials")
    control, reason, signature, (x, y, r, b), rgb_sha, masks = template
    _require(type(obs["overlay"]) is int and obs["overlay"] == control
             and obs.get("render_ordinal") == 41 and obs.get("frame") == obs.get("room_frame") == 75
             and obs.get("tick") == 0, "overlay conflicts with measured input phase")
    _require(check_layout({"draws": layers[:24] + layers[-1:]}, floor) == (13, 10, 11),
             "unsupported scene behind overlay")
    try:
        signatures = draw_signatures(trace, draws)
    except ValueError as exc:
        raise ReplayError(_RULE, "unverified overlay composition") from exc
    _require(digest(canonical(signatures[24:])) == signature, "unexpected overlay geometry or state")
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    _require(digest(rgb[y:b, x:r].tobytes()) == rgb_sha, "unverified visible overlay panel")
    pixels = {}
    for n, expected in zip((25, 27), masks, strict=True):
        keys = [primitive_id(n, first, 2) for first in range(0, draws[n]["triangles"], 2)]
        _, mask = replay.ablate_primitives(*keys)
        _require(digest(mask.tobytes()) == expected, "unverified overlay contribution")
        pixels[f"draw-{n}"] = int(mask.sum())
    return False, reason, pixels


def inspect_screen(evidence, replay, trace, floor, materials, numbers, hearts, *, digits=None):
    """Report the observed proof or the first rejection, with no release authority."""
    try:
        playable, reason, pixels = _decision(evidence, replay, trace, floor, materials, numbers, hearts,
                                            digits=digits)
    except ReplayError as exc:
        if exc.rule_id != _RULE:
            raise
        return {"status": "unresolved", "rule": _RULE, "reason": exc.detail}
    return {"status": "candidate", "rule": _RULE, "reason": reason,
            "playable": playable, "pixels": pixels}


def screen_rule(game: Path, visual: dict) -> TaskRule:
    """Build a local rule for the measured HUD, pause menu and console.

    A rule is eligible for independent replay checks only. Neither constructing
    this rule nor passing it grants training eligibility or certifies coverage.
    """
    uploads, digits, atlas = upload_index(visual), load_digits(game), heart_index(game, visual)

    def prove(evidence, replay):
        tables = screen_calibration.load_all()
        document = getattr(evidence, "observation", None)
        _require(type(document) is dict, "missing or malformed observation")
        obs = document.get("offline_candidates")
        _require(type(obs) is dict, "missing or malformed offline candidates")
        trace = replay_stream(evidence)
        draws = evidence.snapshot["draws"]
        floor = inspect_floor(trace, draws, obs)
        return _decision(evidence, replay, trace, floor, material_report(trace, draws, uploads, floor),
                         inspect_digits(digits, replay.model_rgb, obs),
                         inspect_hearts(atlas, trace, draws, uploads), tables=tables, digits=digits)[0]

    def label(evidence, replay):
        return TaskLabels({"screen": {"playable": prove(evidence, replay)}},
                          {_POINTER: LeafConclusion("VALUE", _RULE)})

    def validate(evidence, replay, result):
        playable = prove(evidence, replay)
        if (result.labels.keys() != {"screen"} or type(result.labels["screen"]) is not dict
                or result.labels["screen"].keys() != {"playable"}
                or result.labels["screen"]["playable"] is not playable
                or result.leaves != {_POINTER: LeafConclusion("VALUE", _RULE)}):
            raise ReplayError(_RULE, "screen label differs from visual proof")
        return frozenset({_POINTER})

    return TaskRule(lambda: lambda e, r: label(e, r), validate)
