"""Only an admitted native session receives the prepared reset capability."""

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

from isaacvision.gym.bridge.actions import CANDIDATES, ESC
from isaacvision.gym.bridge.scene import Placement
from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.env import launch
from isaacvision.gym.env.core import IsaacEnv


def test_only_verified_actions_and_mod_control_can_prepare():
    config = load_config(DEFAULT_CONFIG)
    with (
        patch("isaacvision.gym.diagnostics.verified_actions", return_value=CANDIDATES) as verify,
        patch.object(launch, "_session") as session,
    ):
        launch.open_scenario(config=config)
        verify.assert_called_once_with(config=config)
        session.assert_called_once_with(
            config, frozenset(CANDIDATES) - {ESC}, public_hud=True, scenario=True
        )
        for cfg in (
            config.with_minimap(False),
            replace(config, runtime=replace(config.runtime, control="keyboard")),
            replace(config, display=replace(config.display, width=640, height=360)),
        ):
            with pytest.raises(ValueError):
                launch.open_scenario(config=cfg)
        session.assert_called_once()


def test_prepared_mutations_are_only_accepted_as_a_whitelisted_reset():
    window = Mock(width=854, height=480)
    conn = Mock()
    args = dict(
        control="mod", timeout=1, pause_renders=4, verifier=Mock(), allowed=(0,), public_hud=True
    )
    env = IsaacEnv(window, conn, "a" * 32, **args, scenario=True)
    placement = Placement("ctrl", "backpack", 0, 0, 320, 280, 80)
    for options in (
        None,
        {},
        {"comparison_items": True},
        {"placement": "seed"},
        {"placement": placement, "goal": 2},
        {"placement": replace(placement, x=330)},
        {"placement": replace(placement, side="0\nSTEP 1 0")},
    ):
        with pytest.raises(ValueError):
            env.reset(seed=1, options=options)
    with pytest.raises(ValueError):
        env.reset(options={"placement": placement})
    regular = IsaacEnv(window, conn, "a" * 32, **args)
    with pytest.raises(ValueError):
        regular.reset(seed=1, options={"placement": placement})
    conn.sendall.assert_not_called()
    env.close()
