"""Check the two configuration entry points against the same TOML layers."""

import pickle
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import pytest

from isaacvision.config import DEFAULT_CONFIG, Config, load_config, loader
from isaacvision.gym.config import Config as GymConfig
from isaacvision.gym.config import load_config as load_gym


def test_project_and_environment_share_the_same_immutable_launch_settings(tmp_path, monkeypatch):
    local = tmp_path / "local.toml"
    local.write_text(
        '[paths]\naction_report="reports/{width}-{minimap}.json"\n'
        '[display]\nwidth=640\n[pretrain]\noutput_dir="private"\n'
    )
    monkeypatch.setattr(loader, "_LOCAL_CONFIG", local)
    project, gym = load_config(), load_gym()
    assert type(project) is Config and type(gym) is GymConfig
    assert not hasattr(gym, "pretrain")
    assert all(getattr(project, f.name) == getattr(gym, f.name) for f in fields(gym))
    assert project.paths.action_report == tmp_path / "reports/640-hidden.json"
    assert project.pretrain.output_dir == tmp_path / "private"
    assert project.pretrain.recipe == DEFAULT_CONFIG.parent / "recipes/pretraining.toml"
    assert load_config(DEFAULT_CONFIG).pretrain.output_dir != project.pretrain.output_dir
    with pytest.raises(FrozenInstanceError):
        project.display = gym.display

    # A spawned worker must not depend on the overlay or silently reread stage settings.
    local.write_text("invalid TOML")
    restored = pickle.loads(pickle.dumps(project))
    assert restored == project
    assert load_gym(restored) is load_config(restored) is restored
    native = load_gym(restored, hide_minimap=False)
    assert native.paths.action_report == tmp_path / "reports/640-native.json"
    assert native.pretrain is restored.pretrain
    with pytest.raises(TypeError, match="project snapshot"):
        load_config(gym)


def test_configuration_selection_does_not_probe_resource_locations(tmp_path, monkeypatch):
    profile = tmp_path / "profile.toml"
    profile.write_text(
        '[paths]\naction_report="report-{minimap}.json"\n'
        'build_dir="unused"\n[pretrain]\nmodel_dir="models"\n'
    )
    (tmp_path / "unused").symlink_to(tmp_path / "unused")
    (tmp_path / "models").symlink_to(tmp_path / "models")

    def unexpected(path, *args, **kwargs):
        pytest.fail(f"configuration traversed a resource path: {path}")

    monkeypatch.setattr(Path, "resolve", unexpected)
    for read in (load_gym, load_config):
        cfg = read(profile)
        assert cfg.with_minimap(False).paths.action_report == tmp_path / "report-native.json"
        literal = tmp_path / "chosen-{minimap}.json"
        selected = read(cfg, action_report=literal, hide_minimap=False)
        assert selected.with_minimap(True).paths.action_report == literal
        assert selected.paths.build_dir == tmp_path / "unused"


@pytest.mark.parametrize("entry", ["[pretrian]\nmode='full'", "[pretrain]\nsead=5", "unknown=2"])
def test_both_readers_reject_unknown_names(tmp_path, entry):
    path = tmp_path / "invalid.toml"
    path.write_text(entry)
    for read in (load_config, load_gym):
        with pytest.raises(ValueError, match=r"unknown setting|invalid configuration section"):
            read(path)


def test_environment_does_not_instantiate_an_unrequested_stage(tmp_path):
    path = tmp_path / "profile.toml"
    path.write_text("[pretrain]\nseed=false\n[display]\nwidth=640\n")
    assert load_gym(path).display.width == 640
    with pytest.raises(ValueError, match="pretrain.seed"):
        load_config(path)
