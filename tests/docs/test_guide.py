"""Static checks for public Markdown and its executable syntax."""

from __future__ import annotations

import ast
import re
import subprocess
import tomllib
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = ("README.md", "docs/isaac-env.md", "docs/pretraining.md", "THIRD_PARTY.md")
FENCE = re.compile(r"^( *)(`{3,}|~{3,})(.*)$")
LINK = re.compile(r"!?\[[^\]]*\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\s*\)")
REFERENCE = re.compile(r"^\s*\[([^]]+)\]:\s*(?:<([^>]+)>|(\S+))", re.MULTILINE)
REFERENCE_USE = re.compile(r"!?\[[^]]*\]\[([^]]*)\]")


def document_blocks(path: Path, text: str) -> list[tuple[str, str, int]]:
    """Return fenced code blocks, removing the fence's common indentation."""
    blocks: list[tuple[str, str, int]] = []
    opening: tuple[int, str, str, int] | None = None
    body: list[str] = []
    for number, line in enumerate(text.splitlines(), 1):
        match = FENCE.match(line)
        if opening is None:
            if match:
                opening = (len(match.group(1)), match.group(2), match.group(3).strip(), number)
                body = []
        elif (
            match and match.group(2)[0] == opening[1][0] and len(match.group(2)) >= len(opening[1])
        ):
            indent, _, info, start = opening
            normalized = "\n".join(
                row[indent:] if row.startswith(" " * indent) else row for row in body
            )
            blocks.append(
                (info.split(maxsplit=1)[0].lower() if info else "", normalized + "\n", start + 1)
            )
            opening = None
        else:
            body.append(line)
    assert opening is None, f"{path}: unterminated fenced code block at line {opening[3]}"
    return blocks


def heading_anchors(text: str) -> set[str]:
    """Build GitHub-style heading anchors, including duplicate suffixes."""
    counts: dict[str, int] = {}
    anchors: set[str] = set()
    for line in text.splitlines():
        match = re.match(r"^ {0,3}#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not match:
            continue
        title = re.sub(r"!?(\[([^]]*)\])\([^)]*\)", r"\2", match.group(1))
        title = re.sub(r"`+([^`]+)`+", r"\1", title)
        title = re.sub(r"[*_~]", "", title).casefold().strip()
        slug = re.sub(r"[^\w\- ]", "", title, flags=re.UNICODE)
        slug = re.sub(r"\s+", "-", slug)
        duplicate = counts.get(slug, 0)
        counts[slug] = duplicate + 1
        anchors.add(slug if duplicate == 0 else f"{slug}-{duplicate}")
    return anchors


def markdown_targets(text: str) -> list[str]:
    """Collect inline and reference-style destinations outside fenced code."""
    visible_lines: list[str] = []
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        match = FENCE.match(line)
        if fence is None:
            if match:
                fence = (match.group(2)[0], len(match.group(2)))
                visible_lines.append("")
            else:
                visible_lines.append(line)
        elif match and match.group(2)[0] == fence[0] and len(match.group(2)) >= fence[1]:
            fence = None
            visible_lines.append("")
        else:
            visible_lines.append("")
    visible = "\n".join(visible_lines)
    references = {
        match.group(1).strip().casefold(): match.group(2) or match.group(3)
        for match in REFERENCE.finditer(visible)
    }
    targets = [match.group(1) or match.group(2) for match in LINK.finditer(visible)]
    for match in REFERENCE_USE.finditer(visible):
        key = (match.group(1) or "").strip().casefold()
        if key in references:
            targets.append(references[key])
    return targets


def test_public_documents_and_local_links() -> None:
    errors: list[str] = []
    for relative in DOCUMENTS:
        source = ROOT / relative
        assert source.is_file(), f"missing public document: {relative}"
        text = source.read_text(encoding="utf-8")
        for target in markdown_targets(text):
            parsed = urlsplit(target)
            if parsed.scheme or target.startswith("//"):
                continue
            destination = (
                (source.parent / unquote(parsed.path)).resolve() if parsed.path else source
            )
            label = f"{relative}: {target!r}"
            if not destination.exists():
                errors.append(f"{label} points to a missing local file")
            elif parsed.fragment and destination.is_file():
                try:
                    destination_text = destination.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                if unquote(parsed.fragment) not in heading_anchors(destination_text):
                    errors.append(f"{label} points to a missing heading anchor")
    assert not errors, "\n".join(errors)


def test_document_code_fence_syntax() -> None:
    errors: list[str] = []
    for relative in DOCUMENTS:
        source = ROOT / relative
        text = source.read_text(encoding="utf-8")
        for language, code, line in document_blocks(source, text):
            filename = f"{relative}:{line}"
            if language in {"python", "py"}:
                try:
                    ast.parse(code, filename=filename)
                except SyntaxError as exc:
                    errors.append(f"{filename}: Python syntax: {exc.msg}")
            elif language in {"sh", "bash"}:
                result = subprocess.run(
                    ["bash", "-n"], input=code, text=True, capture_output=True, check=False
                )
                if result.returncode:
                    errors.append(f"{filename}: shell syntax: {result.stderr.strip()}")
            elif language == "toml":
                try:
                    tomllib.loads(code)
                except tomllib.TOMLDecodeError as exc:
                    errors.append(f"{filename}: TOML syntax: {exc}")
    assert not errors, "\n".join(errors)


def test_documented_default_config_is_valid_toml() -> None:
    """Keep the shipped configuration used by the guide parseable."""
    with (ROOT / "isaacvision.toml").open("rb") as config:
        parsed = tomllib.load(config)
    assert isinstance(parsed, dict)


def test_documented_environment_api_is_importable() -> None:
    """The guide's public environment entry points must remain importable."""
    from isaacvision.gym import IsaacEnv, open_game

    assert callable(IsaacEnv)
    assert callable(open_game)


def test_guide_project_imports_and_module_commands_resolve() -> None:
    """Check the illustrated paths without executing the examples or starting a game."""
    for relative in DOCUMENTS:
        _check_project_references(ROOT / relative)


def _check_project_references(guide: Path) -> None:
    for language, code, line in document_blocks(guide, guide.read_text(encoding="utf-8")):
        if language in {"python", "py"}:
            for node in ast.walk(ast.parse(code)):
                if not isinstance(node, ast.ImportFrom) or not node.module:
                    continue
                if node.module.startswith("isaacvision."):
                    module = import_module(node.module)
                    for alias in node.names:
                        assert hasattr(module, alias.name), f"{guide}:{line}: {alias.name}"
        elif language in {"sh", "bash"}:
            for name in re.findall(r"\bpython\s+-m\s+((?:isaacvision|tools)\.[\w.]+)", code):
                assert find_spec(name) is not None, f"{guide}:{line}: {name}"
