"""Keep the delay intervention tied to the online decision gate."""

from importlib.util import find_spec

import numpy as np
import pytest

__test__ = find_spec("torch") is not None


def test_late_commands_are_hidden_and_exercise_the_policy_gate(monkeypatch):
    from isaacvision.models.worldtoken import history
    from isaacvision.pretrain.training import causality

    for task in (causality._COIN, causality._KEY):
        assert not np.any(causality._late_goal(task, 4))
    monkeypatch.setattr(history, "goal_available", lambda *_: True)
    with pytest.raises(ValueError, match="late goal admitted"):
        causality._late_goal(causality._COIN, 4)
