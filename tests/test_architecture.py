"""Verify the import boundaries even for local, optional and type-checking imports."""

import ast
import subprocess
import sys
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "isaacvision"
INFRASTRUCTURE = {"isaacvision.config.loader", "isaacvision.config.paths"}


def _imports(path, modules):
    package = ".".join(path.parent.relative_to(ROOT).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parent = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                child = f"{parent}.{alias.name}"
                yield child if child in modules else parent


@pytest.fixture(scope="module")
def dependencies():
    files = {
        ".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__"): p
        for p in PACKAGE.rglob("*.py")
    }
    graph = {}
    for name, path in files.items():
        imports = {dep for dep in _imports(path, files) if dep.startswith("isaacvision.")}
        assert imports <= files.keys(), (name, imports - files.keys())
        graph[name] = imports
    return graph


def test_internal_imports_are_acyclic(dependencies):
    # Include imports in functions so a cycle cannot be hidden by deferring it.
    assert len(tuple(TopologicalSorter(dependencies).static_order())) == len(dependencies)


def test_environment_and_shared_models_do_not_depend_on_a_training_stage(dependencies):
    for name, imports in dependencies.items():
        package = name.removeprefix("isaacvision.").partition(".")[0]
        if name in INFRASTRUCTURE or name == "isaacvision":
            assert imports <= INFRASTRUCTURE, (name, imports)
        elif name == "isaacvision.config":
            assert imports <= INFRASTRUCTURE | {"isaacvision.config.project"}, (name, imports)
        elif package == "gym":
            assert all(d.startswith("isaacvision.gym.") or d in INFRASTRUCTURE for d in imports), (
                name,
                imports,
            )
        elif package == "models":
            allowed = INFRASTRUCTURE | {
                "isaacvision.gym.bridge.actions",
                "isaacvision.gym.observation",
            }
            assert all(d.startswith("isaacvision.models.") or d in allowed for d in imports), (
                name,
                imports,
            )
        elif name == "isaacvision.config.project":
            assert all(
                d in INFRASTRUCTURE
                or d.startswith(("isaacvision.gym.config", "isaacvision.pretrain.config"))
                for d in imports
            ), imports


def test_pretraining_layers_do_not_import_their_orchestrator(dependencies):
    prefix = "isaacvision.pretrain."
    # Only allow the lower-level runtime services used in each business layer.
    allowed = {
        "config": set(),
        "observation": set(),
        "scenario": {"config", "observation", "runtime.artifacts"},
        "evaluation": {"scenario", "runtime.artifacts"},
        "teacher": {
            "scenario",
            "evaluation",
            "runtime.artifacts",
            "runtime.processes",
            "runtime.sources",
        },
        "data": {"scenario", "teacher", "evaluation", "runtime.artifacts"},
        "training": {"data", "runtime.artifacts"},
    }
    for name, imports in dependencies.items():
        if not name.startswith(prefix):
            continue
        source = name.removeprefix(prefix)
        group = source.partition(".")[0]
        local = {d.removeprefix(prefix) for d in imports if d.startswith(prefix)}
        if group not in {"__main__", "pipeline"}:
            assert not any(d.startswith(("pipeline", "__main__")) for d in local), (name, local)
        if group in allowed:
            for dep in local:
                target = dep if dep.startswith("runtime.") else dep.partition(".")[0]
                assert target == group or target in allowed[group], (name, dep)
        if source in {"runtime.artifacts", "runtime.sources", "runtime.resources"}:
            assert not local, (name, local)


def test_gym_and_model_tests_can_run_without_stage_fixtures(dependencies):
    for package in ("gym", "models"):
        for path in (ROOT / "tests" / package).rglob("*.py"):
            for dep in _imports(path, dependencies):
                assert not dep.startswith(("isaacvision.pretrain", "tests.pretrain")), (path, dep)


def test_configuration_and_public_interfaces_import_in_clean_processes():
    config = """
import sys
from isaacvision.gym.config import DEFAULT_CONFIG, load_config
assert load_config(DEFAULT_CONFIG).display.hide_minimap
assert 'isaacvision.config.project' not in sys.modules
assert 'isaacvision.pretrain' not in sys.modules
assert 'isaacvision.models' not in sys.modules
"""
    interfaces = """
from isaacvision.gym import IsaacEnv, open_game
from isaacvision.gym.observation import PublicView, counts_at
assert 'isaacvision.models' not in sys.modules
from isaacvision.models.worldtoken.history import Prefix
from isaacvision.models.worldtoken.spec import trainable_shapes
assert len(trainable_shapes()) == 41
assert 'isaacvision.pretrain' not in sys.modules
from isaacvision.config import load_config as load_project
assert load_config(load_project(DEFAULT_CONFIG)).pretrain.mode == 'smoke'
assert all(name.startswith('isaacvision.pretrain.config')
           for name in sys.modules if name.startswith('isaacvision.pretrain.'))
assert 'torch' not in sys.modules
"""
    for arguments in (["-S", "-c", config], ["-c", config + interfaces]):
        subprocess.run([sys.executable, "-B", *arguments], check=True, cwd=ROOT, timeout=30)
