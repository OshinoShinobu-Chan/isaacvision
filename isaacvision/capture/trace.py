"""Read IVT1 OpenGL presentation diagnostic evidence from the ReShade add-on.

All fields are little-endian, packed without alignment. The complete trace is
at most 256 KiB. Its 20-byte header (``<4sIIII``) contains magic ``b"IVT1"``,
flags (bit 0: truncated; other bits reserved), total bytes including the
header, number of retained records, and number of observed direct draw
callbacks (saturating at UINT32_MAX). Each record starts with ``<HH``:
type and payload byte length, excluding the record header. The payloads are:

===== ==================== ================================================
Type  Event                Payload in ``struct`` notation and field order
===== ==================== ================================================
1     draw                 IIII: vertices, instances, first vertex/instance
2     draw_indexed         IIIiI: indices, instances, first index, signed
                           base vertex, first instance
3     render_targets       II: count, depth view ID; I per color view ID
4     viewports            II: first slot, count; 6f per viewport (x, y,
                           width, height, min and max depth)
5     pipeline             II: stage mask, pipeline ID
6     dynamic_states       I: count; II per (state enum, raw value)
7     descriptors          IIIIIII: stage mask, layout ID, parameter, type,
                           binding, array offset, count; entries below
8     constants            IIIIIQ: stage mask, layout ID, parameter, first
                           word, word count, FNV-1a-64 of up to the first
                           64 words as little-endian bytes
9     vertex_buffers       II: first slot, count; IQI per (buffer ID,
                           byte offset, byte stride)
10    index_buffer         IQI: buffer ID, byte offset, index element size
11    buffer_alloc         IQI: buffer ID, bytes, initial data supplied (0/1)
12    buffer_update        IQQ: buffer ID, byte offset, byte size
13    buffer_map           IQQI: buffer ID, byte offset, byte size, access
14    resource_view        III: view ID, resource ID, usage mask
15    draw_indirect        IIQII: command enum, buffer ID, byte offset,
                           requested command count, byte stride
===== ==================== ================================================

Descriptor entries are ``I`` for a sampler (type 0) or view (2–5, 10),
``II`` for a view and sampler (1), and ``IQQ`` for buffer ID, byte offset
and byte size (6–9). SDK descriptor and mapping sizes of UINT64_MAX mean
the whole range; in vertex buffer bindings, all-ones offset/stride denotes
an unavailable field. Lists hold the first min(count, 64) elements
(including viewport and vertex binding lists that start at nonzero slots).
Object IDs are frame-local; zero denotes null and UINT32_MAX denotes
anonymization overflow. The truncation flag covers omitted records/array
elements, constant fingerprint limits, and exhausted alias storage.
Enum and mask values are from ReShade 6.9.1. The trial build omits types
5, 9 and 10 to avoid extra driver queries on every changed vertex array.

This is an ordered, same-thread stream of observed SDK callbacks between
matching presentations, excluding the presentation/effect interval. It has
no initial state snapshot; a skipped bind does not establish the binding.
Device-level resource records describe observations on the same device
during that interval, with no guaranteed link to a particular draw.
Neither a draw request nor a buffer update/map callback proves GPU execution
or changed bytes. Indirect draw parameters, client-memory geometry, buffer
contents, shaders, texture contents, and implicit/unreported state are not
available, and OpenGL can hide drawable changes within a shared context.
Viewport depth fields reflect SDK-reported values, sometimes defaults.
Even an untruncated trace is incomplete diagnostic evidence, unsuitable for
replay or as a training sample. An absent trace is represented outside this
format; empty bytes are invalid here.
"""

from __future__ import annotations

import struct

__all__ = ["MAX_TRACE_BYTES", "parse_trace", "trace_summary"]

MAX_TRACE_BYTES = 256 * 1024
_HEADER = struct.Struct("<4sIIII")
_RECORD = struct.Struct("<HH")
_TRUNCATED = 1
_ITEM_LIMIT = 64
_CONSTANT_WORD_LIMIT = 64


def _layout(fmt: str, names: str) -> tuple[struct.Struct, list[str]]:
    return struct.Struct("<" + fmt), names.split()


_FIXED = {
    1: ("draw", _layout("IIII", "vertex_count instance_count first_vertex first_instance")),
    2: (
        "draw_indexed",
        _layout("IIIiI", "index_count instance_count first_index vertex_offset first_instance"),
    ),
    5: ("pipeline", _layout("II", "stages pipeline_id")),
    8: (
        "constants",
        _layout("IIIIIQ", "stages layout_id parameter first_word word_count digest"),
    ),
    10: ("index_buffer", _layout("IQI", "buffer_id offset index_size")),
    11: ("buffer_alloc", _layout("IQI", "buffer_id size has_initial_data")),
    12: ("buffer_update", _layout("IQQ", "buffer_id offset size")),
    13: ("buffer_map", _layout("IQQI", "buffer_id offset size access")),
    14: ("resource_view", _layout("III", "view_id resource_id usage")),
    15: ("draw_indirect", _layout("IIQII", "command buffer_id offset count stride")),
}
_ARRAYS = {
    3: ("render_targets", _layout("II", "count depth_view_id"), "color_view_ids", _layout("I", "")),
    4: (
        "viewports", _layout("II", "first count"), "viewports",
        _layout("6f", "x y width height min_depth max_depth"),
    ),
    6: ("dynamic_states", _layout("I", "count"), "states", _layout("II", "state value")),
    7: (
        "descriptors",
        _layout("IIIIIII", "stages layout_id parameter descriptor_type binding array_offset count"),
        "entries", None,
    ),
    9: (
        "vertex_buffers", _layout("II", "first count"), "bindings",
        _layout("IQI", "buffer_id offset stride"),
    ),
}
_VIEW = _layout("I", "view_id")
_BUFFER = _layout("IQQ", "buffer_id offset size")
_DESCRIPTOR_ITEMS = {
    0: _layout("I", "sampler_id"),
    1: _layout("II", "view_id sampler_id"),
    2: _VIEW, 3: _VIEW, 4: _VIEW, 5: _VIEW,
    6: _BUFFER, 7: _BUFFER, 8: _BUFFER, 9: _BUFFER,
    10: _VIEW,
}


def _array_event(kind: int, data: memoryview, truncated: bool) -> dict:
    name, (prefix, names), item_key, item_layout = _ARRAYS[kind]
    if len(data) < prefix.size:
        raise ValueError(f"short {name} payload")
    event = dict(zip(names, prefix.unpack_from(data)), kind=name)
    count = event["count"]
    if count == 0 and kind != 3:
        raise ValueError(f"empty {name} callback")
    if count > _ITEM_LIMIT and not truncated:
        raise ValueError(f"{name} clipping without truncation flag")

    if kind == 7:
        item_layout = _DESCRIPTOR_ITEMS.get(event["descriptor_type"])
        if item_layout is None:
            raise ValueError("unknown descriptor type")
    item, names = item_layout
    if len(data) != prefix.size + min(count, _ITEM_LIMIT) * item.size:
        raise ValueError(f"invalid {name} item length")
    items = item.iter_unpack(data[prefix.size:])
    event[item_key] = [dict(zip(names, entry)) if names else entry[0] for entry in items]
    return event


def _fixed_event(kind: int, data: memoryview, truncated: bool) -> dict:
    name, (payload, names) = _FIXED[kind]
    if len(data) != payload.size:
        raise ValueError(f"invalid {name} payload length")
    event = dict(zip(names, payload.unpack(data)), kind=name)
    if kind == 8:
        count = event["word_count"]
        if count == 0 or (count > _CONSTANT_WORD_LIMIT and not truncated):
            raise ValueError("invalid constant word count or truncation flag")
        event["sampled_words"] = min(count, _CONSTANT_WORD_LIMIT)
    elif kind == 11:
        if event["has_initial_data"] not in (0, 1):
            raise ValueError("invalid buffer initial-data flag")
        event["has_initial_data"] = bool(event["has_initial_data"])
    elif kind == 13 and event["access"] not in (2, 3, 4):
        raise ValueError("invalid write-map access")
    elif kind == 15 and event["command"] not in (1, 2):
        raise ValueError("invalid indirect draw command")
    if kind in (11, 12, 13, 15) and event["buffer_id"] == 0:
        raise ValueError(f"null buffer in {name}")
    if kind == 14 and event["view_id"] == 0:
        raise ValueError("null resource view")
    return event


def trace_summary(data: bytes) -> dict:
    """Validate IVT1 events and return the counters stored alongside the frame."""
    if not data:
        return {}
    parsed = parse_trace(data)
    return {"trace_truncated": parsed["truncated"], "draw_count": parsed["draw_count"],
            "trace_events": parsed["event_count"]}


def parse_trace(data: bytes) -> dict:
    """Decode a bounded IVT1 diagnostic trace, preserving callback order.

    ``draw_count`` counts observed direct draw callbacks even if the trace
    filled up. ``recorded_draw_count`` counts direct draw records in
    ``events``; indirect requests are separate events.

    Raises:
        TypeError: If data is not bytes.
        ValueError: If the header or any record is malformed.
    """
    if not isinstance(data, bytes):
        raise TypeError("trace must be bytes")
    if not _HEADER.size <= len(data) <= MAX_TRACE_BYTES:
        raise ValueError("invalid trace size")
    magic, flags, size, event_count, draw_count = _HEADER.unpack_from(data)
    if magic != b"IVT1":
        raise ValueError("unknown trace magic/version")
    if flags & ~_TRUNCATED:
        raise ValueError("unknown trace flags")
    if size != len(data) or event_count > (size - _HEADER.size) // _RECORD.size:
        raise ValueError("inconsistent trace size or record count")

    truncated = bool(flags & _TRUNCATED)
    events = []
    recorded_draw_count = 0
    position = _HEADER.size
    view = memoryview(data)
    for _ in range(event_count):
        if position + _RECORD.size > size:
            raise ValueError("short trace record header")
        kind, length = _RECORD.unpack_from(view, position)
        position += _RECORD.size
        end = position + length
        if end > size:
            raise ValueError("short trace record payload")
        payload = view[position:end]
        if kind in _FIXED:
            event = _fixed_event(kind, payload, truncated)
        elif kind in _ARRAYS:
            event = _array_event(kind, payload, truncated)
        else:
            raise ValueError(f"unknown trace event type: {kind}")
        events.append(event)
        recorded_draw_count += kind in (1, 2)
        position = end

    if position != size:
        raise ValueError("unaccounted trace bytes")
    if recorded_draw_count > draw_count or (recorded_draw_count != draw_count and not truncated):
        raise ValueError("inconsistent direct draw count")
    return {
        "version": 1,
        "kind": "diagnostic_evidence",
        "draw_count": draw_count,
        "recorded_draw_count": recorded_draw_count,
        "event_count": event_count,
        "truncated": truncated,
        "events": events,
    }
