"""Local IVG1 replay adapter and per-presentation visual evidence checks."""

from __future__ import annotations

import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from isaacvision.dataset.replay import (
    DrawGroup,
    DrawPrimitive,
    ReplayError,
    ReplayRegistration,
    ReplayRegistry,
)

from .. import ROOT
from ..capture import display, graphics, impact
from ..capture.graphics import MAX_TRACE, PIXELS
from ..capture.segment import draw_groups
from ..effects import target_inputs
from ..effects.creep_edits import pool_edits
from ..hud import hud_hourglass
from ..hud.layers.heart_edits import heart_edits
from ..io import canonical, digest, unpack
from ..room import dice_edits
from ..room.door_edits import door_edits
from ..visual.icon_layers import edit_quads, hud_addresses, pickup_edits
from ..world import bed_templates
from ..world.player_edits import player_edits
from .atlas_edits import resource_edits
from .ownership import recorded_groups, spans


@contextmanager
def _worker(game, trace):
    """One subprocess per restore; only trace and edits go into its private socket."""
    command = [sys.executable, "-m", "isaacvision.controlled.replay.render", str(game.resolve()), "--serve"]
    parent, child = socket.socketpair()
    with parent, child, tempfile.TemporaryFile() as log, display.server(display.mesa_environment()) as (_, env):
        process = subprocess.Popen(command, env=env, cwd=ROOT,
                                   stdin=child, stdout=child, stderr=log, start_new_session=True)
        child.close()
        try:
            parent.settimeout(45)
            parent.sendall(struct.pack("<I", len(trace)))
            parent.sendall(trace)

            def render(omit, draw, rgba):
                no_pixels = draw is None or isinstance(draw, dict) and bool(
                    draw.keys() & {"uv", "pool", "door", "pose", "dice"})
                expected = 0 if no_pixels else 4096
                if len(omit) > 2048 or len(rgba) != expected:
                    raise ReplayError("AL-RPL-02", "excessive edit")
                end = time.monotonic() + 45
                parent.settimeout(45)
                parent.sendall(canonical([omit, draw]) + rgba)
                buffer = bytearray(PIXELS)
                rest = memoryview(buffer)
                while rest:
                    left = end - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("Mesa replay deadline")
                    parent.settimeout(left)
                    count = parent.recv_into(rest)
                    if count == 0:
                        log.seek(0)
                        raise ReplayError("AL-RPL-01", "Mesa replay ended: " +
                                          log.read(8192).decode(errors="replace")[-360:])
                    rest = rest[count:]
                return bytes(buffer)

            yield render
        finally:
            parent.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)


def replay_stream(evidence):
    snapshot = evidence.snapshot
    resource, = snapshot["resources"]
    with evidence.open_resource(resource) as stream:
        trace = unpack(stream.read(MAX_TRACE + 1), MAX_TRACE)
    row = evidence.row
    if (digest(trace) != snapshot["stream_sha256"]
            or trace[:68] != b"IVG1" + row["bind_token"].encode()
            or trace[68:76] != struct.pack("<Q", row["present_seq"])):
        raise ReplayError("AL-FRM-01", "stream from another swap")
    return trace


def hud_replacements(trace, draws, groups, icons, controls=None):
    """Add the dedicated state atlas separately from ordinary item slots."""
    try:
        hud, grid = hud_addresses(trace, draws, groups, icons)
        state = hud_hourglass.replacement_layer(trace, draws, groups, icons, controls)
    except ReplayError:
        raise
    except ValueError as exc:
        raise ReplayError("AL-RPL-04", "invalid HUD replacement inventory") from exc
    if state is not None:
        if (33, 0) in hud or grid:
            raise ReplayError("AL-RPL-04", "overlapping secondary state icon")
        hud[33, 0] = state
    return hud, grid


class _Restore:
    def __init__(self, render, evidence, trace, icons, pockets=None, spells=None, controls=None, targets=None,
                 *, game=None):
        self._render = render
        self._furniture = None
        self._icons = icons
        self._edits = {}
        self._atlas = {}
        self._spans = {}
        self._primitives = {}
        groups = []
        draws, recorded = evidence.snapshot["draws"], evidence.snapshot["draw_groups"]
        hud, _ = hud_replacements(trace, draws, recorded, icons, controls)
        world = pickup_edits(trace, draws, recorded, evidence.observation["offline_candidates"], icons)
        reticle = target_inputs.edits(draws, recorded, targets, trace=trace)
        if reticle:
            if reticle.keys() & world.keys() or targets.keys() & icons.keys():
                raise ReplayError("AL-RPL-04", "overlapping reticle edits")
            world = {**world, **reticle}
            self._icons = {**icons, **targets}
        atlas = {}

        def register(edits):
            if atlas.keys() & edits.keys() or any(n in edited_draws for n, _ in edits):
                raise ReplayError("AL-RPL-04", "ambiguous atlas edit")
            atlas.update(edits)

        all_draws = [n for edit in world.values() for n in edit["draws"]]
        quads = [quad for edit in hud.values() for quad in edit_quads(draws, edit)]
        hud_draws = {n for n, _ in quads}
        if (len(set(all_draws)) != len(all_draws) or len(set(quads)) != len(quads)
                or hud_draws.intersection(all_draws)):
            raise ReplayError("AL-RPL-04", "overlapping icon edits")
        edited_draws = set(all_draws) | hud_draws
        register({(n, 0): choices for n, choices in resource_edits(trace, draws).items()})
        register(heart_edits(trace, draws))
        register(door_edits(trace, draws, recorded))
        pools = pool_edits(trace, draws, recorded)
        player = player_edits(trace, draws, recorded)
        register(pools)
        register(player)
        dice = dice_edits.edits(trace, draws, recorded)
        register(dice)
        tagged = pools.keys() | player.keys() | dice.keys()
        if pockets is not None:
            from ..hud.layers.pocket_edits import pocket_edits
            register(pocket_edits(trace, draws, *pockets))
        if spells is not None:
            from ..hud.layers.spell_layers import spell_edits
            register(spell_edits(trace, draws, *spells))
        pose = bed_templates.stack(trace, draws) if game is not None else None
        if pose is not None:
            from ..world import bed_edits
            bed_templates.check_owner(recorded)
            if 11 in edited_draws or any(n == 11 for n, _ in atlas):
                raise ReplayError("AL-RPL-04", "overlapping furniture edits")
            try:
                rebuild = bed_edits.build(game, trace, draws, pose.anchor, pose.form.key)
            except ValueError as exc:
                raise ReplayError("AL-RPL-04", "unverified furniture edits") from exc
            self._furniture = game, rebuild, bed_edits.KEYS
        for group in recorded:
            key = group["id"]
            self._spans[key] = spans(group)
            primitives = []
            for draw, first, count in self._spans[key]:
                # Provide individually addressable pairs without assuming
                # they are sprites. A rule must still prove the geometry.
                step = 2 if first % 2 == count % 2 == 0 else 1
                for start in range(first, first + count, step):
                    primitive = primitive_id(draw, start, step)
                    self._primitives[primitive] = (draw, start, step)
                    choices = ()
                    if self._furniture and primitive == bed_templates.BODY:
                        choices = self._furniture[2]
                    elif draw in world and start == 0:
                        choices = world[draw]["keys"]
                        addresses = world[draw]["draws"]
                        self._edits[primitive] = addresses[0] if len(addresses) == 1 else addresses
                    elif (draw, start) in hud and step == 2 and group["source"] is None:
                        layer = hud[draw, start]
                        choices = layer["keys"]
                        if "tiles" in layer:
                            self._edits[primitive] = {"hourglass": draw}
                            if self._icons.keys() & layer["tiles"].keys():
                                raise ReplayError("AL-RPL-04", "overlapping atlas candidates")
                            self._icons = {**self._icons, **layer["tiles"]}
                        elif "strip" in layer:
                            self._edits[primitive] = {"strip": [draw, layer["strip"]]}
                        elif "pair_first" in layer:
                            self._edits[primitive] = {"pair": [draw, start]}
                        else:
                            self._edits[primitive] = layer["draws"]
                    elif ((draw, start) in atlas and step == 2
                          and (group["source"] is not None) == ((draw, start) in tagged)):
                        choices = tuple(atlas[draw, start])
                        self._atlas[primitive] = atlas[draw, start]
                    primitives.append(DrawPrimitive(primitive, key, choices))
            groups.append(DrawGroup(key, tuple(primitives)))
        self._groups = tuple(groups)

    def inventory(self):
        return self._groups

    def render_without_primitives(self, ids):
        if (not ids or any(key not in self._primitives for key in ids)
                or len(set(ids)) != len(ids)):
            raise ReplayError("AL-RPL-02", "unknown, empty or repeated primitive selection")
        return self._render(tuple(self._primitives[key] for key in ids), None, b"")

    def render(self, *, ablate=(), replace=None):
        if replace is not None:
            primitive, candidate = replace
            if self._furniture and primitive == bed_templates.BODY:
                game, rebuild, keys = self._furniture
                if ablate or type(candidate) is not str or candidate not in keys:
                    raise ReplayError("AL-RPL-04", "invalid furniture replacement")
                # Changing the sheet dimensions also changes the vertex and
                # UV arrays. Render the bounded local reconstruction in a
                # fresh context; never pass arbitrary textures to the worker.
                try:
                    return graphics.replay(rebuild(candidate), game)
                except ValueError as exc:
                    raise ReplayError("AL-RPL-02", "failed furniture replay") from exc
            if not ablate and candidate in self._atlas.get(primitive, {}):
                return self._render((), self._atlas[primitive][candidate], b"")
            if (ablate or primitive not in self._edits or candidate not in self._icons
                    or not any(p.id == primitive and candidate in p.replacements
                               for g in self._groups for p in g.primitives)):
                raise ReplayError("AL-RPL-04", "unisolated replacement")
            return self._render((), self._edits[primitive], self._icons[candidate])
        if len(set(ablate)) != len(ablate) or any(k not in self._spans for k in ablate):
            raise ReplayError("AL-RPL-02", "unknown or repeated draw group")
        return self._render(tuple(span for key in ablate for span in self._spans[key]), None, b"")


def primitive_id(draw: int, first: int, count: int) -> str:
    """Frame-local address in the backend's independently checked triangle inventory."""
    return f"d{draw}-t{first}-n{count}"


class _Backend:
    def __init__(self, game, icons, pockets=None, spells=None, controls=None, targets=None):
        self.game = game
        self.icons = dict(icons)
        self.pockets = pockets
        self.spells = spells
        self.controls = controls
        self.targets = dict(targets) if targets is not None else None

    def validate_evidence(self, evidence):
        trace = replay_stream(evidence)
        snap = evidence.snapshot
        obs = evidence.observation["offline_candidates"]
        draws = draw_groups(trace)
        if canonical(snap.get("draws")) != canonical(draws):
            raise ReplayError("AL-RPL-02", "source inventory differs from recorded vertices")
        if isinstance(obs, dict) and "impact" in obs:
            try:
                impact.check_observation(obs, obs["impact"])
                preflight = evidence.observation.get("input_preflight")
                # This stage only has the swap and trace. The screen task
                # verifies focus and the digest against the restored pixels.
                if (type(preflight) is not dict or preflight.get("format") != "iv-x11-input/1"
                        or preflight.get("bind_token") != evidence.row["bind_token"]
                        or type(preflight.get("present_seq")) is not int
                        or preflight["present_seq"] != evidence.row["present_seq"]
                        or type(preflight.get("rgb_sha256")) is not str
                        or not re.fullmatch("[0-9a-f]{64}", preflight["rgb_sha256"])):
                    raise ValueError("missing or mismatched impact preflight")
                impact.check_effect(obs, trace, draws, preflight["rgb_sha256"])
            except ValueError as exc:
                raise ReplayError("AL-FRM-01", "unconfirmed impact presentation") from exc
            valid_phase = True
        elif isinstance(obs, dict) and "overlay" in obs:
            valid_phase = (type(obs["overlay"]) is int and obs["overlay"] in (1, 2)
                           and obs.get("render_ordinal") == 41 and obs.get("paused") is True
                           and obs.get("frame") == obs.get("room_frame") == 75 and obs.get("tick") == 0)
        else:
            valid_phase = isinstance(obs, dict) and obs.get("render_ordinal") in (1, 2)
        if (not isinstance(obs, dict) or obs.get("binding") != "egl-swap-mailbox-v1"
                or obs.get("bind_token") != evidence.row["bind_token"]
                or obs.get("untagged_sha256") != evidence.row["pixels_sha256"]
                or obs.get("greedy") is not False or obs.get("players") != 1
                or type(obs.get("render_ordinal")) is not int
                or not valid_phase or obs.get("hud_offset") != 1):
            raise ReplayError("AL-FRM-01", "unverified mode or presentation")
        if canonical(snap.get("draw_groups")) != canonical(recorded_groups(trace, obs, snap)):
            raise ReplayError("AL-RPL-02", "source inventory differs from recorded vertices")

    @contextmanager
    def restore(self, evidence):
        trace = replay_stream(evidence)
        with _worker(self.game, trace) as render:
            yield _Restore(render, evidence, trace, self.icons, self.pockets, self.spells, self.controls, self.targets,
                           game=self.game)


def linux_registry(game: Path, environment: dict, icons: dict, rules: dict, *,
                   pockets=None, spells=None, controls=None, targets=None) -> ReplayRegistry:
    """Bind trusted local rules to one exact audited environment.

    Unmarked shader ranges are inventoried as unresolved. A rule requiring
    semantic attribution must resolve each such range or reject that task.
    Neither the collector nor a raw package supplies trusted rules. ``pockets``
    and ``spells`` optionally supply the local (atlas index, texture upload index).
    ``controls`` supplies the separate, pinned secondary-icon atlas dictionary.
    ``targets`` supplies the pinned 32×32 comparison uploads for isolated reticles.
    """
    return ReplayRegistry([ReplayRegistration(
        "linux-egl-ivg", "1", digest(canonical(environment)), "controlled", 854, 480,
        _Backend(game, icons, pockets, spells, controls, targets), rules,
    )])
