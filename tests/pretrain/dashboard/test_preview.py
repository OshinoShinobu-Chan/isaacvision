from types import SimpleNamespace

import pytest

from isaacvision.pretrain.dashboard.preview import Preview


class Bus:
    def __init__(self, accepted=True):
        self.accepted = accepted
        self.frames = []
        self.finishes = []

    def frame(self, index, meta, rgb):
        self.frames.append((index, meta, rgb))
        return self.accepted

    def finish(self, index, generation, status):
        self.finishes.append((index, generation, status))
        return True


def _row(step=0, *, ready_ns=100):
    return {
        "rgb": bytes((step, 1, 2)),
        "public": {
            "instance": "12345678" + "a" * 24,
            "run": 2,
            "segment": "12345678" + "a" * 24 + ":2",
            "step": step,
            "present": step + 10,
            "ready_ns": ready_ns,
        },
        "info": {"received": 4},
    }


def _opening():
    origin = _row()
    return SimpleNamespace(
        trial=SimpleNamespace(scenario="pickup"),
        records=[{"public": origin["public"]}],
    )


def test_preview_emits_public_metadata_and_terminal_status(monkeypatch):
    clock = iter((1_000_000_000, 1_100_000_000, 1_200_000_000, 1_300_000_000))
    monkeypatch.setattr("isaacvision.pretrain.dashboard.preview.monotonic_ns", lambda: next(clock))
    bus = Bus()
    preview = Preview(bus, 1, 7, _opening(), {"verb": "pickup", "object": "coin"}, None, 30)
    rgb = b"pixels"
    preview(0, rgb, _row(), None)
    row = _row(1, ready_ns=101)
    preview(1, rgb, row, {"suggested": 4})

    assert [draw[0] for draw in bus.frames] == [1, 1]
    assert bus.frames[0][1] == {
        "instance": "12345678",
        "generation": 7,
        "segment": 2,
        "present": 10,
        "step": 0,
        "ready_ns": 100,
        "scene": "pickup",
        "goal": "coin",
        "action": None,
        "received": None,
        "snapshot": None,
        "status": "opening",
    }
    assert bus.frames[1][1]["action"] == 4
    assert bus.frames[1][1]["received"] == 4
    assert bus.frames[1][1]["status"] == "pending"
    assert preview.finish("accepted", 0.1) == {
        "index": 1,
        "generation": 7,
        "draws": [
            {"meta": bus.frames[0][1], "rgb": _row()["rgb"]},
            {"meta": bus.frames[1][1], "rgb": row["rgb"]},
        ],
        "skipped": 0,
        "rejected": 0,
        "status": "accepted",
    }


@pytest.mark.parametrize(
    "change",
    (
        {"instance": "12345678" + "b" * 24},
        {"run": 3},
        {"segment": "12345678" + "a" * 24 + ":2:1"},
        {"step": 4},
    ),
)
def test_preview_binds_full_identity_and_excludes_preparation_before_publication(change):
    bus = Bus()
    opening = _opening()
    opening.records[-1] = _row(5)
    preview = Preview(bus, 0, 2, opening, {"verb": "drop", "object": "card"}, 3, 30)
    row = _row(5)
    row["public"].update(change)
    with pytest.raises(ValueError, match="preview draw"):
        preview(0, b"rgb", row, None)
    assert not bus.frames
    preview(0, b"rgb", opening.records[-1], None)
    assert bus.frames[0][1]["step"] == 0
    assert bus.frames[0][1]["received"] is None


def test_preview_records_nonblocking_publication_failure():
    bus = Bus(accepted=False)
    preview = Preview(bus, 0, 1, _opening(), {"empty": True}, 0, 30)
    preview(0, b"rgb", _row(), None)
    assert preview.rejected == 1 and preview.draws == []
    assert preview.finish("closed", 0.1)["status"] == "closed"
