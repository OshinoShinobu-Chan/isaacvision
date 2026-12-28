"""Isolated Mesa replay process for one bounded IVG1 draw stream."""

import argparse
import struct
import sys
from pathlib import Path

import glfw
import numpy as np
from OpenGL import GL as gl

from ..capture.graphics import MAX_TRACE, records
from ..effects.creep_edits import edited_pool, pool_edit
from ..io import decode, digest, read
from ..room import dice_edits
from ..room.door_edits import door_bindings, door_edit, edited_door, pose_groups
from ..world.player_edits import edited_player, player_binding, pose_edit
from ..world.player_edits import poses as player_poses
from .atlas_edits import atlas_quad, edited_arrays, uv_edit

# Embedded shaders of the pinned v1.7.9b binary. Keep only the hashes here.
_BUILTIN = {
    (35633, "f984e1db80ea9112aff497f26905ef753d51e323b80aa26f404cc2abaf8d0a71"),
    (35632, "92a608ed0c95a32f3594906c1079bf77e6ffc03ef10273ba78229e6e57470ad3"),
    (35633, "50729861ff942552b9ed9f66f1a7a846385b8ec8893e5e46a4994cf0ae1c197d"),
    (35632, "28aa5a0d11fc1b820bc587e71801ae40401883c36ec3630ae5476d67167ef20c"),
}


def _program(shaders, attrs, allowed):
    program = gl.glCreateProgram()
    for stage, source in shaders:
        if (stage, digest(source)) not in _BUILTIN and (stage, source) not in allowed:
            raise ValueError(f"unrecognized game shader: {stage} ({len(source)} bytes)")
        shader = gl.glCreateShader(stage)
        gl.glShaderSource(shader, source)
        gl.glCompileShader(shader)
        if not gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS):
            raise ValueError("shader compilation failed")
        gl.glAttachShader(program, shader)
        gl.glDeleteShader(shader)
    for index, name in attrs:
        gl.glBindAttribLocation(program, index, name)
    gl.glLinkProgram(program)
    if not gl.glGetProgramiv(program, gl.GL_LINK_STATUS):
        raise ValueError("shader link failed")
    return program


def _uniform(pid, kind, name, data, textures, substitute):
    gl.glUseProgram(pid)
    index = gl.glGetUniformLocation(pid, name)
    if index < 0:
        raise ValueError("inactive uniform")
    if kind == gl.GL_SAMPLER_2D:
        unit, tex = struct.unpack_from("<II", data)
        if substitute is not None and unit == 0:
            tex = substitute
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, textures[tex][0])
        gl.glUniform1i(index, unit)
    elif kind in (gl.GL_INT, gl.GL_BOOL):
        gl.glUniform1i(index, struct.unpack_from("<i", data)[0])
    elif kind == gl.GL_FLOAT_MAT4:
        gl.glUniformMatrix4fv(index, 1, False, np.frombuffer(data, "<f4"))
    else:
        func = {gl.GL_FLOAT: gl.glUniform1fv, gl.GL_FLOAT_VEC2: gl.glUniform2fv,
                gl.GL_FLOAT_VEC3: gl.glUniform3fv, gl.GL_FLOAT_VEC4: gl.glUniform4fv}
        func[kind](index, 1, np.frombuffer(data, "<f4"))


def _texture(tex_id, width, height, fmt, minf, magf, s, t, pixels):
    tex = gl.glGenTextures(1)
    previous = gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D)
    gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
    if fmt not in (gl.GL_RGBA8, gl.GL_RGBA, gl.GL_RGB8, gl.GL_RGB, 3, 4):
        raise ValueError(f"unsupported texture format {fmt:#x}")
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, fmt, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, pixels)
    for param, value in ((gl.GL_TEXTURE_MIN_FILTER, minf), (gl.GL_TEXTURE_MAG_FILTER, magf),
                         (gl.GL_TEXTURE_WRAP_S, s), (gl.GL_TEXTURE_WRAP_T, t)):
        gl.glTexParameteri(gl.GL_TEXTURE_2D, param, value)
    gl.glBindTexture(gl.GL_TEXTURE_2D, previous)
    return tex, width, height


def _state(args, textures, depths, fbo):
    target, depth, *values = args
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo if target else 0)
    if target:
        tex, w, h = textures[target]
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, tex, 0)
        key = depth, w, h
        if depth and key not in depths:
            if len(depths) >= 64:
                raise ValueError("excessive depth buffers")
            buffer = gl.glGenRenderbuffers(1)
            gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, buffer)
            gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_DEPTH_COMPONENT24, w, h)
            depths[key] = buffer
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_RENDERBUFFER,
                                     depths[key] if depth else 0)
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise ValueError("incomplete target")
    gl.glViewport(*struct.unpack("<4i", struct.pack("<4I", *values[:4])))
    gl.glBlendFuncSeparate(*values[4:8])
    gl.glCullFace(values[8])
    gl.glDepthFunc(values[9])
    gl.glAlphaFunc(values[10], 0)
    for flag, on in zip((gl.GL_BLEND, gl.GL_CULL_FACE, gl.GL_DEPTH_TEST, gl.GL_ALPHA_TEST,
                         gl.GL_DITHER), values[11:], strict=True):
        (gl.glEnable if on else gl.glDisable)(flag)


def _draw(program, vertices, arrays, omit):
    gl.glUseProgram(program)
    refs = []
    for a, (dim, kind, norm, data) in arrays.items():
        array = np.frombuffer(data, np.float32 if kind == gl.GL_FLOAT else np.uint8)
        refs.append(array)
        gl.glEnableVertexAttribArray(a)
        gl.glVertexAttribPointer(a, dim, kind, norm, 0, array)
    cursor = 0
    for start, count in sorted(omit):
        if start * 3 < cursor or count < 1 or (start + count) * 3 > vertices:
            raise ValueError("triangle range outside draw")
        if cursor < start * 3:
            gl.glDrawArrays(gl.GL_TRIANGLES, cursor, start * 3 - cursor)
        cursor = (start + count) * 3
    if cursor < vertices:
        gl.glDrawArrays(gl.GL_TRIANGLES, cursor, vertices - cursor)
    for a in arrays:
        gl.glDisableVertexAttribArray(a)


def _prepare(data, game):
    # Replay only shader sources matching the local trusted installation.
    allowed = set()
    for root in ("resources", "resources-dlc3"):
        for suffix, stage in (("vs", gl.GL_VERTEX_SHADER), ("fs", gl.GL_FRAGMENT_SHADER)):
            for path in (game / root / "shaders").glob("*." + suffix):
                source = read(path, 262144)
                allowed.add((stage, source))
    textures, depths, programs = {0: (0, 0, 0)}, {}, {}
    fbo = gl.glGenFramebuffers(1)
    gl.glClampColor(gl.GL_CLAMP_VERTEX_COLOR, gl.GL_FALSE)
    # Only immutable textures and shader programs can be shared across edits.
    # Every render target must start with a recorded clear in this very trace.
    commands = []
    initialized, writable, attributes = set(), set(), {}
    target = depth = None
    for cmd, args in records(data):
        if cmd == "program":
            pid, shaders, attrs = args
            if (pid in programs or len(programs) >= 128 or len(dict(attrs)) != len(attrs)
                    or any(i >= 16 for i, _ in attrs)):
                raise ValueError("invalid program table")
            programs[pid] = _program(shaders, attrs, allowed)
            attributes[pid] = set(dict(attrs))
            continue
        elif cmd == "texture":
            if args[0] in textures or len(textures) > 8192:
                raise ValueError("duplicate texture")
            textures[args[0]] = _texture(*args)
            if args[-1] is None:
                writable.add(args[0])
            else:
                initialized.add(args[0])
            continue
        elif cmd == "state":
            target, depth = args[:2]
            if target and target not in writable:
                raise ValueError("render target not isolated")
        elif cmd == "clear":
            if target is None:
                raise ValueError("clear without target")
            if args[0] & gl.GL_COLOR_BUFFER_BIT:
                initialized.add(target)
            if depth and args[0] & gl.GL_DEPTH_BUFFER_BIT:
                initialized.add((depth, *textures[target][1:]))
        elif cmd == "uniform":
            if args[0] not in programs:
                raise ValueError("uniform without program")
            if args[1] == gl.GL_SAMPLER_2D:
                unit, tex = struct.unpack_from("<II", args[3])
                if not tex or unit >= 32 or tex not in initialized or tex == target:
                    raise ValueError("invalid or uninitialized sampler")
        elif cmd == "draw" and (
                target not in initialized or args[2].keys() != attributes.get(args[0])
                or (depth and (depth, *textures[target][1:]) not in initialized)):
            raise ValueError("draw before initialization")
        commands.append((cmd, args))
    if 0 not in initialized:
        raise ValueError("missing default framebuffer clear")
    return commands, programs, textures, depths, fbo


def _strip_arrays(arrays, vertices, selection):
    """Rebind a measured shadow/face pair to one 32×32 comparison image."""
    width, height, tile = selection
    before = atlas_quad((width, height), (32 * tile, 0, 32 * (tile + 1), 32))
    if (vertices != 12 or arrays.get(2) != (2, 0x1406, 0, before * 2)
            or arrays.get(5) != (2, 0x1406, 0, struct.pack("<2f", width, height) * 12)):
        raise ValueError("icon atlas edit differs from the recorded pair")
    return {**arrays, 2: (2, 0x1406, 0, atlas_quad((32, 32), (0, 0, 32, 32)) * 2),
            5: (2, 0x1406, 0, struct.pack("<2f", 32, 32) * 12)}


def _draw_pair(program, vertices, arrays, first, original, replacement):
    """Change the sampler for exactly one half of a two-icon batch in place order."""
    full = atlas_quad((32, 32), (0, 0, 32, 32))
    if (vertices != 24 or arrays.get(2) != (2, 0x1406, 0, full * 4)
            or arrays.get(5) != (2, 0x1406, 0, struct.pack("<2f", 32, 32) * 24)):
        raise ValueError("shared trinket edit differs from the recorded pairs")
    gl.glActiveTexture(gl.GL_TEXTURE0)
    try:
        for offset in (0, 4):
            gl.glBindTexture(gl.GL_TEXTURE_2D, replacement if offset == first else original)
            _draw(program, vertices, arrays, ((4 - offset, 4),))
    finally:
        gl.glBindTexture(gl.GL_TEXTURE_2D, original)


def _render(prepared, omit, replace, icon=None, uv=None, strip=None, pair=None, pool=None, door=None,
            pose=None, dice=None):
    commands, programs, textures, depths, fbo = prepared
    number, original = 0, None
    requested = set()
    if replace:
        selection = replace[0]
        requested = {selection} if type(selection) is int else set(selection)
    remaining = requested.copy()
    skipped = {}
    for draw, first, count in omit or ():
        skipped.setdefault(draw, []).append((first, count))
    for cmd, args in commands:
        if cmd == "state":
            _state(args, textures, depths, fbo)
        elif cmd == "clear":
            gl.glClearColor(*args[1:5])
            gl.glClearDepth(args[5])
            gl.glClear(args[0])
        elif cmd == "uniform":
            pid, kind, name, raw = args
            tex = replace[1] if number in requested else None
            if tex is not None and kind == gl.GL_SAMPLER_2D and raw[:4] == bytes(4):
                if number not in remaining or tex not in textures:
                    raise ValueError("ambiguous texture substitution")
                if icon is not None:
                    original = struct.unpack_from("<I", raw, 4)[0]
                    if textures[original][1:] != (strip[:2] if strip is not None else (32, 32)):
                        raise ValueError("expected an isolated 32x32 icon")
                remaining.remove(number)
            _uniform(programs[pid], kind, name, raw, textures, tex)
        elif cmd == "draw":
            pid, n, arrays = args
            if strip is not None and number in requested:
                arrays = _strip_arrays(arrays, n, strip)
                strip = None
            if uv is not None and uv[0] == number:
                arrays = edited_arrays(arrays, n, uv)
                uv = None
            if pool is not None and pool[0] == number:
                arrays = edited_pool(arrays, n, pool)
                pool = None
            if door is not None and number == door[0]:
                n, arrays = edited_door(arrays, n, door[:3], signature=door[3])
                door = None
            if pose is not None and pose[0] == number:
                arrays = edited_player(arrays, n, pose[:2], shutters=pose[2])
                pose = None
            if dice is not None and number == dice_edits.DRAW:
                n, arrays = dice
                dice = None
            if pair is not None and number in requested:
                if original is None or number in remaining or skipped:
                    raise ValueError("missing or ambiguous shared trinket sampler")
                _draw_pair(programs[pid], n, arrays, pair, textures[original][0], textures[replace[1]][0])
                pair = None
            else:
                _draw(programs[pid], n, arrays, skipped.pop(number, ()))
            number += 1
    if skipped or remaining or any(edit is not None for edit in (uv, strip, pair, pool, door, pose, dice)):
        raise ValueError("unmatched substitution or ablation")
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)
    return gl.glReadPixels(0, 0, 854, 480, gl.GL_BGRA, gl.GL_UNSIGNED_BYTE)


def _serve(prepared, game=None, trace=None):
    # Commands arrive only from the local adapter. No filenames, executable
    # code, shader sources, reference frame or game state on this channel.
    source = sys.stdin.buffer
    door_poses = {}
    bindings = None
    player_controls = player_address = None
    dice_batch = dice_forms = None
    for _ in range(8192):
        line = source.readline(65537)
        if not line:
            return
        if len(line) > 65536 or not line.endswith(b"\n"):
            raise ValueError("invalid replay request")
        spans, draw = decode(line)
        icon = uv = strip = pair_first = pool = door = pose = dice = None
        if type(draw) is dict and draw.keys() == {"strip"}:
            pair = draw["strip"]
            if (type(pair) is not list or len(pair) != 2 or any(type(v) is not int for v in pair)
                    or not 0 <= pair[1] < 4):
                raise ValueError("invalid trinket strip selection")
            draw, strip = pair[0], (128, 32, pair[1])
        if type(draw) is dict and draw.keys() == {"hourglass"}:
            if type(draw["hourglass"]) is not int:
                raise ValueError("invalid state icon selection")
            draw, strip = draw["hourglass"], (256, 64, 3)
        if type(draw) is dict and draw.keys() == {"pair"}:
            pair = draw["pair"]
            if (type(pair) is not list or len(pair) != 2 or any(type(v) is not int for v in pair)
                    or pair[1] not in (0, 4)):
                raise ValueError("invalid shared trinket selection")
            draw, pair_first = pair
        if type(draw) is dict:
            if spans:
                raise ValueError("cannot ablate during an atlas edit")
            if "pool" in draw:
                pool = pool_edit(draw)
            elif "door" in draw:
                address, track, index = door_edit(draw)
                if game is None or trace is None:
                    raise ValueError("missing local door assets")
                if bindings is None:
                    from ..capture.segment import draw_groups

                    # Derive the atlas from this process's immutable stream.
                    # Vertex arrays alone cannot distinguish the left doors.
                    bindings = door_bindings(trace, draw_groups(trace))
                if address not in bindings or bindings[address][1] != track:
                    raise ValueError("door track disagrees with recorded atlas")
                if track not in door_poses:
                    door_poses[track] = pose_groups(game, track)
                door = address, track, door_poses[track][index][0], bindings[address][0]
            elif "dice" in draw:
                index = dice_edits.selection(draw)
                if game is None or trace is None:
                    raise ValueError("missing local dice floor assets")
                if dice_batch is None:
                    from ..capture.segment import draw_groups

                    dice_batch = dice_edits.binding(trace, draw_groups(trace))
                    if dice_batch is None:
                        raise ValueError("unverified dice floor draw")
                    dice_forms = dice_edits.forms(game)
                dice = dice_edits.replacement(dice_batch, dice_forms, index)
            elif "pose" in draw:
                target, index = pose_edit(draw)
                if game is None or trace is None:
                    raise ValueError("missing local player assets")
                if player_controls is None:
                    from ..capture.segment import draw_groups

                    player_address = player_binding(trace, draw_groups(trace))
                    player_controls = player_poses(game)
                if player_address is None or target != player_address[0]:
                    raise ValueError("player pose disagrees with recorded pair")
                pose = target, player_controls[index], player_address[1]
            else:
                uv = uv_edit(draw)
        elif draw is not None:
            if type(draw) is int:
                draw = [draw]
            if (spans or type(draw) is not list or not 1 <= len(draw) <= 2
                    or any(type(n) is not int or not 0 <= n < 8192 for n in draw)
                    or draw != sorted(set(draw))):
                raise ValueError("invalid replacement operation")
            icon = source.read(4096)
            if len(icon) != 4096:
                raise ValueError("truncated icon")
            textures = prepared[2]
            # The pinned collectible sampler uses RGBA, nearest, clamp-to-edge.
            if -1 not in textures:
                textures[-1] = _texture(-1, 32, 32, 6408, 9728, 9728, 33071, 33071, icon)
            else:
                gl.glBindTexture(gl.GL_TEXTURE_2D, textures[-1][0])
                gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, 32, 32, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, icon)
        image = _render(prepared, spans, None if icon is None else (draw, -1),
                         icon, uv, strip, pair_first, pool, door, pose, dice)
        sys.stdout.buffer.write(image)
        sys.stdout.buffer.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("game", type=Path)
    parser.add_argument("--omit", type=int, nargs=3, action="append")
    parser.add_argument("--replace", type=int, nargs=2)
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.serve:
        size, = struct.unpack("<I", sys.stdin.buffer.read(4))
        if not 76 < size <= MAX_TRACE or args.omit or args.replace:
            raise ValueError("invalid renderer initialization")
        trace = sys.stdin.buffer.read(size)
    else:
        trace = sys.stdin.buffer.read(MAX_TRACE + 1)
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    try:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(854, 480, "IV replay", None, None)
        if not window:
            raise RuntimeError("cannot create replay context")
        glfw.make_context_current(window)
        prepared = _prepare(trace, args.game)
        if args.serve:
            _serve(prepared, args.game, trace)
        else:
            sys.stdout.buffer.write(_render(prepared, args.omit, args.replace))
    finally:
        glfw.terminate()


if __name__ == "__main__":
    main()
