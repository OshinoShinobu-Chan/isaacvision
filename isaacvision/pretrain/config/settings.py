"""Portable configuration shared by scene workers, training and the read-only UI."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from isaacvision.config.loader import path_text

PATHS = ("recipe", "output_dir", "model_dir")


def resolve_setting(key: str, value: object, base: Path) -> object:
    """Resolve storage and recipe paths relative to the file that supplied them."""
    if key not in PATHS:
        return value
    return base / Path(path_text(f"pretrain.{key}", value)).expanduser()


@dataclass(frozen=True, slots=True)
class Settings:
    """Freeze one run's scheduling, numerical and resource settings.

    Notes:
        The recipe limits remain hard ceilings. Full mode only authorizes
        offline inspection. Paths are resolved at the declaring TOML layer.
        No setting can turn a diagnostic recording into a training sample.

    Attributes:
        recipe (Path): Absolute versioned scenario TOML.
        mode (str): "smoke" or "full".
        output_dir (Path): Parent of new private run directories.
        model_dir (Path): Parent of new private snapshot directories.
        seed (int): Nonzero 32-bit root for independent streams.
        settle_ticks (int): Neutral preparation ticks, 70..150.
        decision_ms (int): Per-step teacher budget, 1..2000 ms.
        producers (int): Independent game processes, 2..4.
        pool_frames (int): Frame capacity including final observations, 776..4096.
        queue_timeout (float): Positive worker wait in seconds, at most 300.
        cpu_threads (int): Training process CPU thread limit, 1..32.
        device (str): CUDA device for this single-GPU version.
        precision (str): BF16 autocast with FP32 master weights.
        microbatch (int): Windows per microbatch, 1 or 2; eight per update.
        history (int): Decision history, fixed to 16 for this architecture.
        auxiliary_slots (int): Record capacity, 4..32 including key history.
        learning_rate (float): Positive peak AdamW rate, at most 0.01.
        warmup (float): Fraction of scheduled updates for warmup, 0..0.5.
        end_fraction (float): Final rate as a fraction of peak, 0..1.
        beta1 (float): First moment coefficient in [0, 1).
        beta2 (float): Second moment coefficient in [0, 1).
        epsilon (float): Positive optimizer stabilizer, at most 0.001.
        weight_decay (float): AdamW decay in [0, 1].
        clip_norm (float): Positive global gradient bound, at most 10.
        memory_gib (int): Maximum unified working set in GiB, 12..96.
        disk_gib (int): Local run and checkpoint allocation in GiB, 2..64.
        port (int): Loopback HTTP port, 0 for dynamic or 1024..65535.
        preview_fps (int): Maximum encode rate per stream, 1..15 Hz.
        preview_width (int): Maximum thumbnail width in pixels, 160..854.
        max_clients (int): Simultaneous read-only connections, 8..64.
        stale_seconds (float): Frame age limit in seconds, 0.2..30.
    """

    recipe: Path
    mode: Literal["smoke", "full"]
    output_dir: Path
    model_dir: Path
    seed: int
    settle_ticks: int
    decision_ms: int
    producers: int
    pool_frames: int
    queue_timeout: float
    cpu_threads: int
    device: Literal["cuda"]
    precision: Literal["bf16"]
    microbatch: int
    history: int
    auxiliary_slots: int
    learning_rate: float
    warmup: float
    end_fraction: float
    beta1: float
    beta2: float
    epsilon: float
    weight_decay: float
    clip_norm: float
    memory_gib: int
    disk_gib: int
    port: int
    preview_fps: int
    preview_width: int
    max_clients: int
    stale_seconds: float

    @classmethod
    def from_toml(cls, values: dict) -> "Settings":
        """Read the merged section after resolving paths at their declaring file."""
        if (
            values["mode"] not in ("smoke", "full")
            or values["device"] != "cuda"
            or values["precision"] != "bf16"
        ):
            raise ValueError("unsupported pretraining mode, device or precision")
        integers = {
            "seed": (1, 2**32 - 1),
            "settle_ticks": (70, 150),
            "decision_ms": (1, 2000),
            "producers": (2, 4),
            "pool_frames": (8 * 97, 4096),
            "cpu_threads": (1, 32),
            "microbatch": (1, 2),
            "history": (16, 16),
            "auxiliary_slots": (4, 32),
            "memory_gib": (12, 96),
            "disk_gib": (2, 64),
            "port": (0, 65535),
            "preview_fps": (1, 15),
            "preview_width": (160, 854),
            "max_clients": (8, 64),
        }
        for key, (low, high) in integers.items():
            value = values[key]
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"pretrain.{key} must be an integer in [{low}, {high}]")
        if 0 < values["port"] < 1024:
            raise ValueError("use an unprivileged port or 0")
        for key, low, high in (
            ("queue_timeout", 0.001, 300),
            ("learning_rate", 1e-9, 0.01),
            ("warmup", 0, 0.5),
            ("end_fraction", 0, 1),
            ("beta1", 0, math.nextafter(1.0, 0.0)),
            ("beta2", 0, math.nextafter(1.0, 0.0)),
            ("epsilon", 1e-12, 0.001),
            ("weight_decay", 0, 1),
            ("clip_norm", 1e-6, 10),
            ("stale_seconds", 0.2, 30),
        ):
            value = values[key]
            if type(value) not in (float, int) or not low <= value <= high:
                raise ValueError(f"pretrain.{key} must be in [{low}, {high}]")
        return cls(**values)
