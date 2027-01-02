"""Exercise development reconstruction at the parent end of two worker pipes."""

import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.pipeline import reproduce
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from tests.pretrain.scenario.test_identity import _BASELINE, _DETOUR, _SEED, _records


@pytest.fixture
def pair(tmp_path, monkeypatch):
    config = load_config(DEFAULT_CONFIG)
    config = replace(config, admission=replace(config.admission, baseline_sha256=_BASELINE))
    recipe = load_recipe(config.pretrain.recipe)
    trial = replace(schedule(recipe, config.pretrain)["rules"][0], placement=_DETOUR, seed=_SEED)
    workers = [dict(index=i, instance=c * 32, save_id=c * 64) for i, c in enumerate(("a", "c"))]
    sides = [
        dict(
            key=trial.key, records=_records(_DETOUR, instance=w["instance"]), summary={"same": True}
        )
        for w in workers
    ]

    @contextmanager
    def clients(*args, **kwargs):
        assert kwargs["recipe_digest"] == recipe.digest
        yield [SimpleNamespace(send=lambda index: None) for _ in workers], workers

    monkeypatch.setattr(reproduce, "game_workers", clients)
    monkeypatch.setattr(reproduce, "collect", lambda *_: sides)
    monkeypatch.setattr(reproduce, "baseline_digest", lambda *_: _BASELINE)
    root = tmp_path / "starts"

    def rebuild():
        return reproduce.rebuild(config, (trial,), root, deadline=float("inf"))

    return rebuild, sides, root


def test_reconstruction_uses_the_two_independently_admitted_openings(pair):
    rebuild, sides, root = pair
    result = rebuild()
    assert result["passed"] and result["pairs"][0]["matched"]
    assert result["recipe"] == result["pairs"][0]["trial"]["recipe"]
    assert [s["summary"]["frames"][0]["state"]["tick"] for s in sides] == [90, 90]
    assert json.loads((root / "reconstruction.json").read_bytes())["passed"]


@pytest.mark.parametrize("corrupt", ["public", "checked_ns", "seed", "cold_start", "trial"])
def test_matching_claims_cannot_hide_a_substituted_worker_draw(pair, corrupt):
    rebuild, sides, root = pair
    row = sides[1]["records"][0]
    if corrupt == "public":
        row["public"]["instance"] = sides[0]["records"][0]["public"]["instance"]
    elif corrupt == "checked_ns":
        row["checked_ns"] = row["info"]["ready_ns"] - 1
    elif corrupt == "seed":
        row["info"]["state"]["seed"] = "AAAA AAAA"
    elif corrupt == "cold_start":
        del row["info"]["cold_start"]
    else:
        sides[1]["key"] = "another-trial"
    with pytest.raises(ValueError):
        rebuild()
    result = json.loads((root / "reconstruction.json").read_bytes())
    assert not result["passed"] and not result["pairs"][0]["matched"]


def test_worker_writes_the_completed_draw_before_reporting_it(tmp_path, monkeypatch):
    from isaacvision.gym.observation import PublicView
    from isaacvision.pretrain.scenario import live

    config = load_config(DEFAULT_CONFIG)
    recipe = load_recipe(config.pretrain.recipe)
    trial = replace(schedule(recipe, config.pretrain)["rules"][0], placement=_DETOUR, seed=_SEED)
    row = _records(_DETOUR)[0]
    rgb = np.zeros((480, 854, 3), dtype=np.uint8)
    env = SimpleNamespace(
        reset=lambda **kwargs: (rgb, row["info"]),
        observe_public=lambda: PublicView.from_record(row["public"]),
        scene_evidence=lambda: row["audit"],
    )
    monkeypatch.setattr(live, "verify_hud", lambda *_: row["hud"])
    monkeypatch.setattr(live, "visual_start", lambda *_: row["pixels"])
    commands = iter([0, None])
    messages = []
    port = SimpleNamespace(poll=lambda timeout: True, recv=commands.__next__, send=messages.append)
    reproduce._worker(config, recipe, 0, env, port, tmp_path, [trial], True)
    ((tag, result),) = messages
    assert tag == "start" and result["key"] == trial.key
    (sent,) = result["records"]
    assert json.loads((tmp_path / "00-0.jsonl").read_bytes()) == sent
    assert sent["pixels"] == row["pixels"] and sent["checked_ns"] >= row["public"]["ready_ns"]
    assert (tmp_path / "00-0-00.png").is_file()
