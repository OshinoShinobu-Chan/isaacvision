import json
from copy import deepcopy

import pytest

from isaacvision.config import DEFAULT_CONFIG
from isaacvision.pretrain.__main__ import main
from isaacvision.pretrain.runtime.artifacts import canonical, digest, publish

from .evaluation.test_replay import make_trace


def test_rescore_separates_scores_from_read_only_diagnostics(tmp_path, monkeypatch, capsys):
    trace = make_trace(monkeypatch)
    path = tmp_path / "trace.json"
    args = ["--config", str(DEFAULT_CONFIG), "rescore", str(path)]
    checksum = publish(path, trace)
    main([*args, "--sha256", checksum])
    output = capsys.readouterr()
    assert json.loads(output.out) == trace["score"]
    assert not output.err

    original = deepcopy(trace["score"])
    trace["score"]["completed"] = 2
    trace["score"]["events"][1]["step"] = 2
    trace["score"]["metrics"]["old/key~"] = None
    del trace["score"]["recovery"]
    saved = canonical(trace)
    path.write_bytes(saved)
    with pytest.raises(ValueError, match="hash"):
        main([*args, "--sha256", checksum])
    assert capsys.readouterr() == ("", "")

    with pytest.raises(SystemExit) as error:
        main([*args, "--sha256", digest(trace)])
    assert error.value.code == 1
    output = capsys.readouterr()
    assert not output.out
    assert json.loads(output.err) == {
        "error": "stored score differs from independent replay",
        "stored": trace["score"],
        "recomputed": original,
        "differences": {
            "/completed": {"stored": 2, "recomputed": 1},
            "/events/1/step": {"stored": 2, "recomputed": 1},
            "/metrics/old~1key~0": {"stored": None},
            "/recovery": {"recomputed": None},
        },
    }
    assert path.read_bytes() == saved
    assert list(tmp_path.iterdir()) == [path]


def test_inspect_rejects_an_unknown_profile_before_loading_inputs(capsys):
    with pytest.raises(SystemExit) as error:
        main(["inspect", "--profile", "partial"])
    assert error.value.code == 2
    assert "--profile" in capsys.readouterr().err


def test_offline_check_exports_a_bound_manifest(tmp_path, capsys):
    config = tmp_path / "config.toml"
    config.write_text('[pretrain]\noutput_dir = "private"\n')
    main(["--config", str(config), "inspect"])
    counts = json.loads(capsys.readouterr().out)
    assert (counts["profile"], counts["combinations"]) == ("smoke", 24)
    (root,) = (tmp_path / "private").iterdir()
    sources = json.loads((root / "sources.json").read_text())
    assert len(sources["partitions"]["screen"]) == 32
    assert len(sources["excluded"]) == 16
    assert digest(sources) == "7883dbff13c461a3f9c40ad4cfeb4d3e4236cbc7c0b8b8b511fd1cd52f544f0b"
    main(["--config", str(config), "inspect", "--sources", str(root / "sources.json")])
    again = json.loads(capsys.readouterr().out)
    assert json.loads((tmp_path / again["directory"] / "sources.json").read_bytes()) == sources
    dev = json.loads((root / "development.json").read_text())
    assert len(dev) == 80 and not any(t["partition"] == "train" for t in dev.values())
    with pytest.raises(ValueError, match="development"):
        main(["--config", str(config), "rebuild", "--trial", "unknown"])
    config.write_text('[pretrain]\nmode = "full"\noutput_dir = "private"\n')
    with pytest.raises(ValueError, match="offline"):
        main(["--config", str(config), "rebuild"])


@pytest.mark.parametrize("command", ["inspect", "rebuild"])
def test_cli_rejects_protected_or_aliased_source_files_before_parsing(
    tmp_path, command, monkeypatch
):
    config = tmp_path / "config.toml"
    config.write_text('[pretrain]\noutput_dir = "private"\n')
    source = tmp_path / "steam-client" / "userdata" / "sources.json"
    source.parent.mkdir(parents=True)
    source.write_text("not JSON")
    alias = tmp_path / "alias.json"
    alias.symlink_to(source)
    ordinary = tmp_path / "ordinary.json"
    ordinary.write_text("not JSON")
    link = tmp_path / "link.json"
    link.symlink_to(ordinary)
    monkeypatch.setenv("STEAM_COMPAT_CLIENT_INSTALL_PATH", str(source.parents[1]))
    for path, error in (
        (source, "personal cloud"),
        (alias, "personal cloud"),
        (link, "real local"),
    ):
        with pytest.raises(ValueError, match=error):
            main(["--config", str(config), command, "--sources", str(path)])
    assert not (tmp_path / "private").exists()


@pytest.mark.parametrize("command", [["inspect"], ["rebuild"], ["compare", "selection"]])
@pytest.mark.parametrize(
    "location",
    ["game/jobs", "outside/jobs", "save/slot.dat", "synced/jobs", "unused/../jobs"],
)
def test_development_commands_do_not_create_unsafe_outputs(
    tmp_path, command, location, monkeypatch
):
    from isaacvision.pretrain.pipeline import reproduce
    from isaacvision.pretrain.teacher import qualification

    config = tmp_path / "config.toml"
    game = tmp_path / "game"
    game.mkdir()
    (tmp_path / "outside").symlink_to(game, target_is_directory=True)
    config.write_text(
        '[paths]\ngame_dir="game"\n[admission]\nbaseline_file="save/slot.dat"\n'
        f'[pretrain]\noutput_dir="{location}"\n'
    )
    monkeypatch.setattr(qualification, "bindings", lambda *a: {})
    monkeypatch.setattr(qualification, "compare", lambda *a, **kw: pytest.fail("unsafe compare"))
    monkeypatch.setattr(reproduce, "rebuild", lambda *a, **kw: pytest.fail("unsafe rebuild"))
    monkeypatch.setenv("OneDrive", str(tmp_path / "synced"))
    with pytest.raises(ValueError, match="outside|real local"):
        main(["--config", str(config), *command])
    assert not list(game.iterdir())
    assert not (tmp_path / location).exists()
    assert not (tmp_path / "jobs").exists()


def test_configured_recipe_cannot_resolve_into_the_game(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[paths]\ngame_dir="game"\n[pretrain]\nrecipe="alias.toml"\n')
    recipe = tmp_path / "game" / "recipe.toml"
    recipe.parent.mkdir()
    recipe.write_text("not TOML")
    (tmp_path / "alias.toml").symlink_to(recipe)
    with pytest.raises(ValueError, match="outside the game"):
        main(["--config", str(config), "inspect"])


def test_teacher_stages_require_the_original_directory_and_frozen_manifest(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[pretrain]\noutput_dir = "private"\n')
    args = ["--config", str(config), "compare"]
    with pytest.raises(ValueError, match="directory"):
        main([*args, "confirmation"])
    with pytest.raises(ValueError, match="directory"):
        main([*args, "selection", "--directory", str(tmp_path)])
    with pytest.raises(ValueError, match="directory"):
        main([*args, "handoff", "--directory", str(tmp_path)])
    assert not (tmp_path / "private").exists()


def test_full_inspection_does_not_load_or_export_live_sources(tmp_path, capsys):
    config = tmp_path / "config.toml"
    config.write_text('[pretrain]\noutput_dir = "private"\n')
    args = ["--config", str(config), "inspect", "--profile", "full"]
    main(args)
    counts = json.loads(capsys.readouterr().out)
    assert counts["profile"] == "full"
    (root,) = (tmp_path / "private").iterdir()
    assert {item.name for item in root.iterdir()} == {"manifest.json"}
    with pytest.raises(ValueError, match="live source files"):
        main([*args, "--sources", str(root / "manifest.json")])
    assert tuple((tmp_path / "private").iterdir()) == (root,)


def test_retention_requires_explicit_development_scope(tmp_path, monkeypatch):
    from isaacvision.pretrain.pipeline import reproduce
    from isaacvision.pretrain.teacher import qualification

    config = tmp_path / "config.toml"
    config.write_text('[pretrain]\noutput_dir = "private"\n')
    args = ["--config", str(config)]
    retention = []

    def rebuild(*args, retain, deadline):
        retention.append(retain)
        return {"pairs": []}

    def compare(*args, retain, deadline):
        retention.append(retain)
        return {"report": {"selected": {}}}

    monkeypatch.setattr(reproduce, "rebuild", rebuild)
    monkeypatch.setattr(qualification, "bindings", lambda *args: {})
    monkeypatch.setattr(qualification, "compare", compare)
    for command in (["rebuild"], ["compare", "selection"]):
        main([*args, *command])
        main([*args, *command, "--retain-frames"])
    assert retention == [False, True, False, True]
    with pytest.raises(ValueError, match="audit"):
        main([*args, "compare", "audit", "--directory", str(tmp_path), "--retain-frames"])
    with pytest.raises(SystemExit):
        main([*args, "check", "--teachers", str(tmp_path), "--retain-frames"])
    for command in ("screen", "train", "evaluate"):
        with pytest.raises(SystemExit):
            main([*args, command, "--retain-frames", "--run", str(tmp_path)])


def test_only_requested_finite_command_is_launched(tmp_path, monkeypatch):
    from isaacvision.pretrain.pipeline import runner
    from isaacvision.pretrain.runtime import registration

    config = tmp_path / "config.toml"
    config.write_text('[pretrain]\noutput_dir = "private"\n')
    commands = []
    root = tmp_path / "frozen"
    monkeypatch.setattr(registration, "register", lambda *a: root)
    monkeypatch.setattr(
        runner,
        "launch",
        lambda c, r, d, stage: commands.append((d, stage)) or {"sha256": "0" * 64},
    )
    args = ["--config", str(config)]
    main([*args, "check", "--teachers", str(tmp_path)])
    for command, flags in [
        ("screen", []),
        ("train", ["--pause"]),
        ("train", ["--resume"]),
        ("evaluate", []),
        ("train", []),
    ]:
        main([*args, command, "--run", str(root), *flags])
    assert commands == [
        (root, n) for n in ("check", "screen", "pause", "resume", "evaluate", "train")
    ]
    with pytest.raises(SystemExit):
        main([*args, "train", "--run", str(root), "--pause", "--resume"])
    with pytest.raises(SystemExit):
        main([*args, "evaluate", "--run", str(root), "--sources", str(root)])
    with pytest.raises(SystemExit):
        main([*args, "check"])
    assert len(commands) == 6
