"""Verify demonstration capture before independent publication."""

from types import SimpleNamespace

import pytest

from isaacvision.pretrain.data import demonstration
from isaacvision.pretrain.runtime.artifacts import digest


@pytest.mark.parametrize("interrupted", [False, True])
def test_capture_writes_the_final_draw_and_never_seals_an_interrupted_sequence(
    monkeypatch, interrupted
):
    calls = []
    ticket = object()
    opening = SimpleNamespace(trial="pickup")
    trace = {"decisions": [8, 0]}
    writer = SimpleNamespace(
        put=lambda t, step, rgb: calls.append(("put", t, step, rgb)),
        seal=lambda t, count: calls.append(("seal", t, count)),
    )

    def demonstrate(*args, observe):
        for step in range(3):
            if step == 2 and interrupted:
                raise TimeoutError("missing final draw")
            observe(step, bytes([step]), {}, None)
        return trace, {"verified": True}

    monkeypatch.setattr(demonstration, "demonstrate", demonstrate)
    args = (None, None, None, opening, "teacher", writer, ticket, lambda *_: None)
    if interrupted:
        with pytest.raises(TimeoutError, match="missing final draw"):
            demonstration.record_demonstration(*args)
    else:
        actual, counters = demonstration.record_demonstration(*args)
        assert actual is trace
        assert counters["frames"] == 3 and counters["review"] == digest({"verified": True})
    expected = [("put", ticket, i, bytes([i])) for i in range(2 if interrupted else 3)]
    if not interrupted:
        expected.append(("seal", ticket, 3))
    assert calls == expected
