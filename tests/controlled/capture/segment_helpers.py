"""Prepare isolated copies with a modified observation and matching local hashes."""

import shutil
from pathlib import Path

import zstandard as zstd

from isaacvision.controlled import io
from isaacvision.controlled.capture import segment


def rewrite_observation(source: Path, target: Path, mutate) -> None:
    """Change a copy and its dependent checksums, leaving the plan intact."""
    shutil.copytree(source, target)
    obs_path = target / "evidence/observation.json"
    observation = io.decode(io.read(obs_path, 32 << 20))
    obs = observation["offline_candidates"]
    mutate(obs)
    observation_bytes = io.canonical(observation)
    obs_path.write_bytes(observation_bytes)
    frames_path = target / "frames.jsonl.zst"
    index_row = io.decode(io.unpack(io.read(frames_path, 8 << 20), 8 << 20))
    index_row["observation_ref"]["sha256"] = io.digest(observation_bytes)
    frames_path.write_bytes(zstd.ZstdCompressor().compress(io.canonical(index_row)))
    manifest_path = target / "source.json"
    manifest = io.decode(io.read(manifest_path, 4 << 20))
    manifest["scene_sha256"] = segment.scene_signature(obs)
    entries = {entry["path"]: entry for entry in manifest["files"]}
    for name in ("evidence/observation.json", "frames.jsonl.zst"):
        data = (target / name).read_bytes()
        entries[name]["sha256"] = io.digest(data)
        entries[name]["bytes"] = len(data)
    manifest_path.write_bytes(io.canonical(manifest))
