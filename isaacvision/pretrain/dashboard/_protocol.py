"""Validate the public dashboard wire schema before publishing anything."""

import json
import math
import re

from isaacvision.models.worldtoken.actions import CLASSES

STATE_LIMIT = 128 * 1024
SCENES = frozenset("pickup chest switch_drop move_shoot".split())
GOALS = frozenset("coin key golden_chest switch drop strafe retreat empty".split())
FRAME_STATUS = frozenset("opening acting pending".split())
FINISH_STATUS = frozenset("accepted rejected success failure closed".split())
_META = frozenset(
    """instance generation segment present step ready_ns scene goal
    action received snapshot status""".split()
)
_STAGES = frozenset(
    "idle warmup screen stream restore policy finished repair recheck decision".split()
)
_METRICS = frozenset(
    """seconds segments steps updates max_seconds max_segments max_steps max_updates throughput
    update_rate wait_seconds memory_free_gib queue backpressure_seconds pool_used pool_capacity
    leases copy_ms transfer_ms sync_ms cpu_percent gpu_percent memory_gib disk_gib model_step
    initial_loss debug_loss preview_ms""".split()
)
_PIPELINE = frozenset("scheduler teacher review pool training policy".split())
_LAYOUTS = frozenset(
    """clear_path detour stationary_start moving_start left_clear right_clear left_visible_threat
    right_visible_threat all""".split()
)


def encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode(
        "ascii"
    )


def integer(value: object, field: str, low: int = 0, high: int = 2**64 - 1) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid dashboard {field}")
    return value


def choice(value: object, field: str, values: frozenset[str]) -> str:
    if type(value) is not str or value not in values:
        raise ValueError(f"invalid dashboard {field}")
    return value


def hex_id(value: object, field: str, low: int, high: int) -> str:
    if (
        type(value) is not str
        or not low <= len(value) <= high
        or re.fullmatch("[0-9a-f]+", value) is None
    ):
        raise ValueError(f"invalid dashboard {field}")
    return value


def _keys(value: object, fields: frozenset[str], *, exact: bool, name: str) -> dict:
    if type(value) is not dict or len(value) > len(fields):
        raise ValueError(f"invalid dashboard {name} fields")
    result = value.copy()
    if (exact and len(result) != len(fields)) or any(
        type(key) is not str or key not in fields for key in result
    ):
        raise ValueError(f"invalid dashboard {name} fields")
    return result


def frame_meta(value: object, *, model: bool, now_ns: int) -> dict:
    meta = _keys(value, _META, exact=True, name="frame")
    hex_id(meta["instance"], "instance", 8, 8)
    integer(meta["generation"], "generation", 1)
    integer(meta["segment"], "segment", 2)
    integer(meta["present"], "present", 1)
    integer(meta["step"], "step", 0, 96)
    integer(meta["ready_ns"], "ready_ns", 1, now_ns)
    choice(meta["scene"], "scene", SCENES)
    choice(meta["goal"], "goal", GOALS)
    choice(meta["status"], "status", FRAME_STATUS)
    if meta["status"] == "opening":
        if meta["step"] != 0 or meta["action"] is not None or meta["received"] is not None:
            raise ValueError("invalid dashboard opening frame")
    else:
        if meta["step"] == 0:
            raise ValueError("dashboard step zero requires an opening frame")
        action, received = meta["action"], meta["received"]
        if type(action) is not int or action not in CLASSES:
            raise ValueError("invalid dashboard action")
        if type(received) is not int or action != received:
            raise ValueError("dashboard action did not match its receipt")
    if model:
        integer(meta["snapshot"], "snapshot")
    elif meta["snapshot"] is not None:
        raise ValueError("invalid dashboard teacher snapshot")
    return meta


def _number(value: object, field: str, *, nullable: bool = True, maximum: float = math.inf) -> None:
    if value is None and nullable:
        return
    if type(value) is int and value.bit_length() <= 64 and 0 <= value <= maximum:
        return
    if type(value) is float and math.isfinite(value) and 0 <= value <= maximum:
        return
    raise ValueError(f"invalid dashboard {field}")


_ALERT = frozenset("severity code source index first last count evidence".split())
_SEVERITY = frozenset(("info", "warning", "fatal"))
_CODES = frozenset(
    """idle starved late stale rejected empty skipped bad_label invalid nonfinite interrupted
    recovered resource preview timeout unknown""".split()
)
_SOURCES = _PIPELINE | {"producer", "preview", "dashboard"}
_EVENT = frozenset("seconds kind step evidence".split())
_KINDS = frozenset("checkpoint restore screen approved rejected update preview policy stop".split())
_CURVE = frozenset(
    """step seconds loss lr grad change targets accuracy press_f1 release_f1 cpu_percent
    gpu_percent memory_gib disk_gib""".split()
)
_RATES = frozenset(("accuracy", "press_f1", "release_f1"))
_PERCENTS = frozenset(("cpu_percent", "gpu_percent"))
_QUALITY = frozenset(
    """scene goal layout scope condition target actual steps unique sources rejected gap
    attempts completed mistakes stops recovery""".split()
)
_SCOPES = frozenset("train debug preview initial short_train".split())
_CONDITIONS = frozenset("all normal_key gold_icon no_key".split())
_PIPE = frozenset("name count rate queue status".split())
_PIPE_STATUS = frozenset("idle warmup running waiting finished stopped".split())
_LISTS = frozenset(("alerts", "events", "curves", "quality", "pipeline"))


def _alert(row: object) -> dict:
    row = _keys(row, _ALERT, exact=True, name="alert")
    choice(row["severity"], "severity", _SEVERITY)
    choice(row["code"], "code", _CODES)
    choice(row["source"], "source", _SOURCES)
    if row["index"] is not None:
        integer(row["index"], "index")
    _number(row["first"], "first", nullable=False)
    _number(row["last"], "last", nullable=False)
    if row["last"] < row["first"]:
        raise ValueError("invalid dashboard alert order")
    integer(row["count"], "count", 1)
    hex_id(row["evidence"], "evidence", 8, 64)
    return row


def _event(row: object) -> dict:
    row = _keys(row, _EVENT, exact=True, name="event")
    _number(row["seconds"], "seconds", nullable=False)
    choice(row["kind"], "kind", _KINDS)
    integer(row["step"], "step")
    hex_id(row["evidence"], "evidence", 8, 64)
    return row


def _curve(row: object) -> dict:
    row = _keys(row, _CURVE, exact=True, name="curve")
    integer(row["step"], "step")
    _number(row["seconds"], "seconds", nullable=False)
    for field in _RATES:
        _number(row[field], field, maximum=1)
    for field in _PERCENTS:
        _number(row[field], field, maximum=100)
    for field in _CURVE - _RATES - _PERCENTS - {"step", "seconds"}:
        _number(row[field], field)
    return row


def _quality(row: object) -> dict:
    row = _keys(row, _QUALITY, exact=True, name="quality")
    choice(row["scene"], "scene", SCENES)
    choice(row["goal"], "goal", GOALS)
    choice(row["layout"], "layout", _LAYOUTS)
    choice(row["scope"], "scope", _SCOPES)
    choice(row["condition"], "condition", _CONDITIONS)
    for field in _QUALITY - {"scene", "goal", "layout", "scope", "condition", "target", "actual"}:
        _number(row[field], field)
    _number(row["target"], "target", nullable=False, maximum=1)
    _number(row["actual"], "actual", nullable=False, maximum=1)
    return row


def _pipeline(row: object) -> dict:
    row = _keys(row, _PIPE, exact=True, name="pipeline")
    choice(row["name"], "name", _PIPELINE)
    choice(row["status"], "status", _PIPE_STATUS)
    for field in ("count", "rate", "queue"):
        _number(row[field], field)
    return row


_ROW_TYPES = {
    "alerts": (24, _alert),
    "events": (32, _event),
    "curves": (64, _curve),
    "quality": (96, _quality),
    "pipeline": (6, _pipeline),
}


def state_bytes(value: object, *, now_ns: int) -> tuple[bytes, int | None]:
    state = _keys(
        value, _METRICS | _LISTS | {"recipe", "stage", "heartbeat_ns"}, exact=False, name="state"
    )
    for field in state.keys() & _METRICS:
        _number(state[field], field)
    if "recipe" in state:
        hex_id(state["recipe"], "recipe", 12, 12)
    if "stage" in state:
        choice(state["stage"], "stage", _STAGES)
    if "heartbeat_ns" in state:
        integer(state["heartbeat_ns"], "heartbeat_ns", 1, now_ns)
    for field in state.keys() & _LISTS:
        maximum, validate = _ROW_TYPES[field]
        rows = state[field]
        if type(rows) is not list or len(rows) > maximum:
            raise ValueError(f"invalid dashboard {field}")
        copied = rows.copy()
        state[field] = [validate(row) for row in copied]
    payload = encode(state)
    if len(payload) >= STATE_LIMIT:
        raise ValueError("dashboard state exceeds its wire limit")
    return payload, state.get("heartbeat_ns")
