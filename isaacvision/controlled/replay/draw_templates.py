"""Recognize measured IVG1 layers without depending on process-local GL names."""

import struct

from ..capture.graphics import records
from ..io import canonical, digest


def draw_signatures(trace: bytes, draws: list, *, normalize=None, variable_uploads=()) -> list[str]:
    """Bind each draw to its preceding clears, shader, buffers and sampler provenance.

    Only used for short, fixed layouts. A signature for a render-target read
    identifies the surface and the last write, not the contents of that write.
    A caller requiring those contents must check the producer as well.
    A variable batch may supply a local ``normalize(index, count, arrays)``
    only if it verifies the variable vertices independently.
    ``variable_uploads`` omits only the payload digest of the named (draw, unit)
    pairs. Each must be a single immutable upload bound to the recorded digest;
    the caller checks its pixels separately. Sampler state stays in the signature.
    """
    if not 0 < len(draws) <= 128:
        raise ValueError("unsupported template length")
    targets = {0: 0}
    variable_uploads = tuple(variable_uploads)
    pending = set(variable_uploads)
    if len(pending) != len(variable_uploads):
        raise ValueError("duplicate variable template upload")
    writes, textures, programs = {}, {}, {}
    clears, uniforms, result = [], [], []
    state = None
    for kind, data in records(trace):
        if kind == "program":
            pid, shaders, attributes = data
            if pid in programs:
                raise ValueError("redefined template shader")
            programs[pid] = ([(stage, digest(raw)) for stage, raw in shaders],
                             [(slot, name.decode()) for slot, name in attributes])
        elif kind == "texture":
            uid, *spec, payload = data
            if uid in textures:
                raise ValueError("redefined template texture")
            textures[uid] = (spec, digest(payload) if payload is not None else None)
        elif kind == "state":
            state, uniforms = data, []
            target = state[0]
            targets.setdefault(target, len(targets))
        elif kind == "clear":
            if not state or len(clears) >= 8:
                raise ValueError("unsupported template clear")
            clears.append((targets[target], data))
            if data[0] & 0x4000:
                writes[target] = None
        elif kind == "uniform":
            if len(uniforms) >= 32:
                raise ValueError("excessive template uniforms")
            pid, datatype, name, value = data
            if datatype == 0x8B5E:
                unit, uid = struct.unpack_from("<II", value)
                if uid not in textures:
                    raise ValueError("unknown template texture")
                spec, payload = textures[uid]
                if payload is None and uid not in writes:
                    raise ValueError("undefined template surface")
                address = len(result), unit
                if address in variable_uploads:
                    if (address not in pending or payload is None or uid in targets
                            or len(result) >= len(draws)
                            or draws[len(result)]["samplers"].get(str(unit)) != {
                                "texture": uid, "width": spec[0], "height": spec[1],
                                "rgba_sha256": payload}):
                        raise ValueError("unbound variable template upload")
                    pending.remove(address)
                    payload = "variable-upload"
                value = (unit, spec, payload, targets.get(uid), writes.get(uid))
            else:
                value = value.hex()
            uniforms.append((pid, datatype, name.decode(), value))
        elif kind == "draw":
            n = len(result)
            pid, count, arrays = data
            if (not state or n >= len(draws) or pid not in programs or draws[n]["target"] != target
                    or draws[n]["program"] != pid or draws[n]["triangles"] * 3 != count
                    or any(p != pid for p, *_ in uniforms)):
                raise ValueError("invalid template draw")
            if normalize is not None:
                count, arrays = normalize(n, count, arrays)
            vertices = sorted((i, *a[:3], digest(a[3])) for i, a in arrays.items())
            result.append(digest(canonical([clears, targets[target], state[1:], programs[pid],
                                            [u[1:] for u in uniforms], count, vertices])))
            writes[target], clears = n, []
    if clears or pending or len(result) != len(draws):
        raise ValueError("incomplete template or trailing clear")
    return result
