"""Exercise the shared TOML overlay and reject invalid budgets before launch."""

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config


def test_pretraining_is_part_of_the_same_immutable_configuration(tmp_path):
    path = tmp_path / "local.toml"
    path.write_text('[pretrain]\nmodel_dir="models"\nport=17633\nmode="full"\n')
    cfg = load_config(path)
    assert cfg.pretrain.model_dir == tmp_path / "models"
    assert cfg.pretrain.output_dir == DEFAULT_CONFIG.parent / "runs/pretraining"
    assert cfg.pretrain.recipe == DEFAULT_CONFIG.parent / "recipes/pretraining.toml"
    assert cfg.pretrain.mode == "full"
    assert cfg.pretrain.port == 17633
    path.write_text("invalid")
    assert load_config(cfg) is cfg
    assert cfg.with_minimap(False).pretrain is cfg.pretrain


@pytest.mark.parametrize(
    "setting",
    [
        "model_dir=''",
        "recipe=3",
        "learning_rate=nan",
        "precision='fp16'",
        "mode='unknown'",
        "device='cpu'",
        "seed=0",
        "seed=true",
        "warmup=1",
        "beta1=1",
        "beta2=-0.1",
        "epsilon=0",
        "queue_timeout=inf",
        "port=22",
        "producers=1",
        "memory_gib=132",
        "disk_gib=0",
        "preview_fps=0",
        "history=2",
        "microbatch=3",
        "auxiliary_slots=3",
        "pool_frames=0",
        "pool_frames=4097",
        "settle_ticks=0",
        "decision_ms=false",
        "max_clients=1",
        "override=true",
    ],
)
def test_reject_pretraining_typos_and_out_of_range_settings(tmp_path, setting):
    path = tmp_path / "bad.toml"
    path.write_text(f"[pretrain]\n{setting}\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_parent_components_are_preserved_until_an_output_is_selected(tmp_path):
    path = tmp_path / "local.toml"
    path.write_text("[pretrain]\noutput_dir='unused/../save'\n")
    cfg = load_config(path)
    assert cfg.pretrain.output_dir == tmp_path / "unused/../save"
