"""Exercise timing admission, evidence, and replay with synthetic local RGB only."""

import json
from contextlib import contextmanager
from dataclasses import replace
from time import monotonic_ns

import numpy as np
import pytest

from isaacvision.gym.bridge.actions import ESC
from isaacvision.gym.bridge.protocol import game_seed
from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.diagnostics import timing
from isaacvision.gym.diagnostics.replay import frames, metadata
from tests.gym.diagnostics.test_verify import _BASELINE, _episode, _proof, _state


class _Game:
    def __init__(self, config, defect):
        self.control = config.runtime.control
        self.instance = "1" * 32
        self.isolation = dict(
            display=":17", port=30117, prefix="isaacvision-test", save_id="e" * 64
        )
        self.pause = config.display.pause_renders
        self.shape = config.display.height, config.display.width, 3
        self.defect = defect
        self.run = 1
        self.actions = []
        self.closed = False

    def _proof(self, run, seed, tick):
        proof = _proof(run, seed, tick, 17)
        return {**proof, "instance": self.instance, "save_id": self.isolation["save_id"]}

    def reset(self, *, seed):
        encoded = game_seed(seed)
        self.run += 1
        self.state = _episode((), self.instance, self.run - 2, self.pause, 17)["start"]
        self.state["seed"] = encoded
        if self.run == 4 and self.defect == "changed_start":
            self.state["x"] += 2
        self.segment = f"{self.instance}:{self.run}"
        proof = self._proof(self.run, encoded, self.state["tick"])
        self.rgb = np.full(self.shape, 1, dtype=np.uint8)
        self.ready = monotonic_ns()
        info = dict(
            kind="reset",
            seed=encoded,
            instance=self.instance,
            segment=self.segment,
            paused=False,
            state=self.state,
            ready_ns=self.ready,
            admission=proof,
        )
        if self.run == 2:
            info["cold_start"] = self._proof(1, game_seed(123), 11)
        return self.rgb.copy(), info

    def step(self, mask):
        self.actions.append(mask)
        old = self.state
        info = dict(
            kind="step",
            instance=self.instance,
            segment=self.segment,
            proposed=mask,
            selected=mask,
            source_ready_ns=self.ready,
            source_tick=old["tick"],
            source_present=old["present"],
            selected_ns=monotonic_ns(),
            terminated=False,
            truncated=False,
        )
        if self.defect == "esc" and mask == ESC:
            info.update(dispatched=mask, dispatched_ns=monotonic_ns())
        if self.defect == "disconnect" or (self.defect == "esc" and mask == ESC):
            disconnected = self.defect == "disconnect"
            info.update(
                kind="fault",
                valid=False,
                paired=False,
                truncated=True,
                at_ns=monotonic_ns(),
                reason="game socket disconnected"
                if disconnected
                else "invalid Esc transition timing",
                error_type="ConnectionError" if disconnected else "ValueError",
                close_error="synthetic private/nonpersisted text",
            )
            return self.rgb.copy(), 0, False, True, info
        info.update(dispatched=mask, dispatched_ns=monotonic_ns(), response_ns=monotonic_ns())
        if self.defect == "terminal":
            info.update(kind="close", terminated=True, valid=False, paired=False, reason="death")
            return self.rgb.copy(), 0, True, False, info
        state, esc = _state(old, old["step"] + 1, mask, old["bombs"], self.pause)
        pixel = 255 if state["paused"] else (mask % 200 + 1)
        rgb = np.full(self.shape, pixel, dtype=np.uint8)
        self.ready = monotonic_ns()
        info.update(
            **esc,
            state=state,
            received=mask,
            paused=bool(state["paused"]),
            valid=True,
            paired=True,
            dropped=0,
            intervening_renders=state["present"] - old["present"] - 1,
            identical_pixels=bool(np.array_equal(rgb, self.rgb)),
            ready_ns=self.ready,
            other_info="synthetic private/nonpersisted text",
        )
        if self.defect == "clock":
            info["response_ns"] = info["source_ready_ns"] - 1
        if self.defect == "selection_before_call":
            info["selected_ns"] = info["source_ready_ns"]
        truncated = self.defect in ("tick", "receipt", "extra_present")
        if self.defect == "tick":
            state["tick"] += 1
            info.update(dropped=1, paired=False, reason="unpaired")
        if self.defect == "receipt":
            state["received"] = 8
            info.update(received=8, reason="input_mismatch")
        if self.defect == "extra_present":
            state["present"] += 1
            info.update(intervening_renders=2, paired=False, reason="unpaired")
        if truncated:
            info.update(valid=False, truncated=True)
        if self.defect == "other_room":
            state["room"] += 1
            state["tick"] += 1
            state["present"] += 20
            info.update(
                transition="room",
                next_segment=self.segment + ":1",
                paired=False,
                valid=False,
                intervening_renders=state["present"] - old["present"] - 1,
            )
        if self.defect == "damage":
            state["red_hearts"] -= 1
        if self.defect == "missing_pressed_query":
            state["pressed_queried"] = 0
        self.rgb, self.state = rgb, state
        return rgb.copy(), 0, False, truncated, info


@pytest.fixture
def config(tmp_path):
    cfg = load_config(DEFAULT_CONFIG)
    return replace(
        cfg,
        admission=replace(
            cfg.admission,
            baseline_file=tmp_path / "baseline.dat",
            baseline_sha256=_BASELINE,
        ),
        display=replace(cfg.display, width=32, height=32),
        paths=replace(
            cfg.paths,
            game_dir=tmp_path / "game",
            action_report=tmp_path / "actions.json",
        ),
    )


def _install_fake(monkeypatch, config, defect=None, *, gate_error=False):
    game = _Game(config, defect)
    events = []

    @contextmanager
    def session():
        events.append("enter")
        try:
            yield game
        finally:
            events.append("close")
            game.closed = True

    def fake_open(*, config):
        events.append("action_gate")
        if gate_error:
            raise ValueError("synthetic private/nonpersisted text")
        return session()

    monkeypatch.setattr(timing, "open_game", fake_open)
    monkeypatch.setattr(
        timing,
        "_evidence",
        lambda cfg: {
            "comparison_sha256": "a" * 64,
            "runtime_identity": {"machine": "test", "wine_sha256": "b" * 64},
            "sources": {"synthetic.py": "c" * 64},
        },
    )
    return game, events


def test_script_random_and_escape_are_reproducible_diagnostic_groups(
    config,
    tmp_path,
    monkeypatch,
):
    game, events = _install_fake(monkeypatch, config)
    output = tmp_path / "timing.json"
    budget = timing.MIN_STEPS + 3
    assert timing.run_timing(config, steps=budget, output=output)
    report = json.loads(output.read_text())
    assert events == ["action_gate", "enter", "close"]
    assert len(game.actions) == budget
    assert report["passed"] and not report["training_eligible"]
    assert report["version"] == 2
    assert report["game"] == "v1.7.9b.J835"
    assert report["render"] == timing.render_settings(config)
    assert "game_sha256" not in report
    assert report["evidence"] == timing._evidence(config)
    assert report["timeouts"]["step"] == config.timeouts.step
    assert "nonpersisted" not in output.read_text()
    assert report["replay"] == {"requested": False, "verified": False}
    assert list(tmp_path.iterdir()) == [output]
    gameplay = report["gameplay"]
    assert gameplay["requested"] == gameplay["validated"] == budget - 4
    assert gameplay["unique_pair_rate"] == 1
    assert gameplay["pixel_comparisons"] == budget - 4
    assert gameplay["repeated_rgb"] > 0 and gameplay["repeated_presentations"] == 0
    assert gameplay["natural_terminations"] == gameplay["unplanned_truncations"] == 0
    assert gameplay["reset_call"]["count"] >= 4
    assert gameplay["response_to_rgb_ready"]["count"] == budget - 4
    assert gameplay["validated_calls_per_s"] == pytest.approx(
        gameplay["validated"] / gameplay["reset_and_wait_wall_s"]
    )
    episodes = report["episodes"]
    plan = list(timing._plan(config.runtime.comparison_seed, budget))
    assert plan == list(timing._plan(config.runtime.comparison_seed, budget))
    assert [(e["group"], e["seed"], e["planned_actions"]) for e in episodes] == [
        (mode, seed, list(masks)) for mode, seed, masks in plan
    ]
    assert len({g["seed"] for g in report["diagnostic_manifest"]["seed_groups"]}) == 3
    assert episodes[0]["cold_start"]["instance"] == game.instance
    assert episodes[0]["cold_start"]["save_id"] == game.isolation["save_id"]
    assert episodes[-1]["planned_actions"] == [0, ESC, ESC, 0]
    pause, resume = episodes[-1]["attempts"][1:3]
    assert pause["recomputed"]["logical_update_delta"] == 0
    assert resume["recomputed"]["logical_update_delta"] == 1
    assert resume["recomputed"]["actual_held_mask"] == 0
    assert report["by_group"]["escape"]["unique_pairs"] == 4
    assert episodes[-1]["boundary"]["reason"] == "step_budget"


def test_changed_action_or_runtime_identity_blocks_timing_replay(config, tmp_path, monkeypatch):
    game, events = _install_fake(monkeypatch, config)
    output, replay = tmp_path / "timing.json", tmp_path / "example"
    original = timing._evidence

    def changed_after_close(cfg):
        evidence = original(cfg)
        if game.closed:
            evidence["comparison_sha256"] = "f" * 64
        return evidence

    monkeypatch.setattr(timing, "_evidence", changed_after_close)
    assert not timing.run_timing(config, steps=timing.MIN_STEPS, output=output, replay=replay)
    assert events == ["action_gate", "enter", "close"]
    report = json.loads(output.read_text())
    assert not report["passed"] and not replay.exists()
    assert report["failures"][0]["phase"] == "evidence_recheck"


def test_identity_change_during_action_verification_stops_before_launch(
    config, tmp_path, monkeypatch
):
    game, events = _install_fake(monkeypatch, config)
    output = tmp_path / "timing.json"
    original = timing._evidence

    def changed_before_enter(cfg):
        evidence = original(cfg)
        if events:
            evidence["runtime_identity"]["wine_sha256"] = "f" * 64
        return evidence

    monkeypatch.setattr(timing, "_evidence", changed_before_enter)
    assert not timing.run_timing(config, steps=timing.MIN_STEPS, output=output)
    report = json.loads(output.read_text())
    assert report["failures"][0]["phase"] == "action_report"
    assert events == ["action_gate"] and not game.actions


@pytest.mark.parametrize(
    ("defect", "detail"),
    [
        ("clock", "invalid response_ns"),
        ("selection_before_call", "invalid selected_ns"),
        ("tick", "logical update was lost"),
        ("receipt", "invalid frame pairing or input receipts"),
        ("extra_present", "unexpected gameplay presentation delta"),
        ("other_room", "action left the controlled starting room"),
        ("damage", "inconsistent red_hearts"),
        ("missing_pressed_query", "missing pressed queries"),
        ("changed_start", "same-seed start changed"),
        ("terminal", "unexpected natural termination"),
        ("disconnect", "fault without a next frame"),
        ("esc", "fault without a next frame"),
    ],
)
def test_bad_evidence_stops_without_retry_or_replay(config, tmp_path, monkeypatch, defect, detail):
    game, events = _install_fake(monkeypatch, config, defect)
    output, replay = tmp_path / "m0.json", tmp_path / "replay"
    assert not timing.run_timing(
        config,
        steps=timing.MIN_STEPS,
        output=output,
        replay=replay,
    )
    report = json.loads(output.read_text())
    assert len(report["failures"]) == 1
    assert detail in report["failures"][0]["detail"]
    assert len(game.actions) == {
        "changed_start": 2 * len(timing._SCRIPT),
        "esc": timing.MIN_STEPS - 2,
    }.get(defect, 1)
    assert events == ["action_gate", "enter", "close"] and game.closed
    assert not replay.exists() and not report["replay"]["verified"]
    assert not report["training_eligible"]
    assert "nonpersisted" not in output.read_text()
    escape_failure = defect == "esc"
    group = report["by_group"]["escape"] if escape_failure else report["gameplay"]
    assert group["natural_terminations"] == (defect == "terminal")
    assert group["unplanned_truncations"] == (defect != "terminal")
    if defect == "tick":
        assert group["missing_logical_updates"] == 1 and group["unique_pairs"] == 0
    if defect == "extra_present":
        assert group["unexpected_gameplay_presentations"] == 1
    if defect == "other_room":
        assert group["unique_pairs"] == group["unavailable_frame_evidence"] == 0
        assert group["missing_logical_updates"] == 1
        assert group["unexpected_gameplay_presentations"] == 1
        assert group["pixel_comparisons"] == 1
    if escape_failure:
        assert group["unique_pairs"] == group["valid_action_receipts"] == 1
        assert group["unavailable_frame_evidence"] == 1


def test_replay_copies_only_verified_gameplay_and_is_encoded_after_teardown(
    config,
    tmp_path,
    monkeypatch,
):
    game, _ = _install_fake(monkeypatch, config)
    original = timing.Recorder

    def after_close(*args, **kwargs):
        assert game.closed
        return original(*args, **kwargs)

    monkeypatch.setattr(timing, "Recorder", after_close)
    output, replay = tmp_path / "timing.json", tmp_path / "replay"
    assert timing.run_timing(
        config,
        steps=timing.MIN_STEPS,
        output=output,
        replay=replay,
    )
    report = json.loads(output.read_text())
    assert report["replay"]["verified"] and report["replay"]["write_and_verify_ns"] > 0
    manifest = metadata(replay)
    assert not manifest["training_eligible"]
    assert manifest["game"] == report["game"]
    assert "game_sha256" not in manifest
    assert manifest["groups"] == report["replay"]["groups"]
    replay_rows = list(frames(replay))
    assert [r["kind"] for r, _ in replay_rows] == ["reset", "step", "step", "close"] * 2
    for record, rgb in replay_rows:
        assert record.get("selected") != ESC
        assert not record.get("paused", False)
        if rgb is not None:
            assert np.max(rgb) != 255
            assert rgb.shape == game.shape
    assert len({group["seed"] for group in manifest["groups"]}) == 2


def test_requires_action_gate_and_does_not_expose_launcher_errors(config, tmp_path, monkeypatch):
    _, events = _install_fake(monkeypatch, config, gate_error=True)
    output = tmp_path / "m0.json"
    assert not timing.run_timing(config, steps=timing.MIN_STEPS, output=output)
    report = json.loads(output.read_text())
    assert events == ["action_gate"]
    assert report["gameplay"]["attempted"] == 0
    assert report["failures"][0]["phase"] == "action_report"
    assert "nonpersisted" not in output.read_text()


def test_published_replay_is_read_and_compared(config, tmp_path, monkeypatch):
    game, _ = _install_fake(monkeypatch, config)

    def different_pixels(path):
        for record, rgb in frames(path):
            assert game.closed
            yield record, rgb ^ 1 if rgb is not None else None

    monkeypatch.setattr(timing, "frames", different_pixels)
    output, replay = tmp_path / "m0.json", tmp_path / "replay"
    assert not timing.run_timing(
        config,
        steps=timing.MIN_STEPS,
        output=output,
        replay=replay,
    )
    report = json.loads(output.read_text())
    assert report["gameplay"]["validated"] == timing.MIN_STEPS - 4
    assert not report["passed"] and not report["replay"]["verified"]
    assert report["failures"][0]["phase"] == "replay"


def test_unsafe_output_never_opens_a_session(config, tmp_path, monkeypatch):
    _, events = _install_fake(monkeypatch, config)
    output = tmp_path / "timing.json"
    output.write_text("keep")
    private_parent = tmp_path / "synced"
    private_parent.mkdir()
    monkeypatch.setenv("OneDrive", str(private_parent))
    config.paths.game_dir.mkdir()
    args = dict(steps=timing.MIN_STEPS, output=tmp_path / "fresh.json")
    for bad in (
        {"output": output},
        {"output": private_parent / "bad.json"},
        {"output": config.paths.game_dir / "bad.json"},
        {"output": config.paths.action_report},
        {"replay": private_parent / "sample"},
        {"replay": args["output"]},
    ):
        with pytest.raises((ValueError, OSError)):
            timing.run_timing(config, **(args | bad))
    assert not events and output.read_text() == "keep"


def test_report_publication_refuses_a_file_created_during_the_run(config, tmp_path, monkeypatch):
    _, events = _install_fake(monkeypatch, config)
    output = tmp_path / "report.json"
    original = timing._rename_noreplace

    def collide(stage, name, parent, path):
        assert path == output
        path.write_text("other writer")
        return original(stage, name, parent, path)

    monkeypatch.setattr(timing, "_rename_noreplace", collide)
    with pytest.raises(FileExistsError):
        timing.run_timing(config, steps=timing.MIN_STEPS, output=output)
    assert events == ["action_gate", "enter", "close"]
    assert output.read_text() == "other writer"
    assert list(tmp_path.iterdir()) == [output]


def test_cli_validates_workload_arguments_before_loading(monkeypatch):
    def fail_load(*args, **kwargs):
        pytest.fail("incomplete CLI reached config loading")

    monkeypatch.setattr(timing, "load_config", fail_load)
    full = [
        "--config=local.toml",
        "--steps=120",
        "--output=timing.json",
    ]
    for index in range(len(full)):
        with pytest.raises(SystemExit) as exc:
            timing.main(full[:index] + full[index + 1 :])
        assert exc.value.code == 2
    for bad_steps in ("True", timing.MIN_STEPS - 1, timing.MAX_STEPS + 1):
        with pytest.raises(SystemExit) as exc:
            timing.main([*full, f"--steps={bad_steps}"])
        assert exc.value.code == 2
