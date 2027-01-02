"""The single-view N1 contract, independent of the optional Torch installation."""

from collections import Counter
from collections.abc import Mapping
from itertools import pairwise
from math import prod
from typing import TypedDict

MODEL_VERSION = "worldtoken-n1-j835-v1"
RGB = (480, 854, 3)
PADDED = (512, 896)
CHANNELS = (12, 96, 144, 192, 384, 768)
FEATURES = 128
WIDTH = 512
HISTORY = 16
READOUTS = 4
CLASSES = 720
HEADS = 4
CELLS = (8, 14)
MATRICES = {
    "vision": 10_674_816,
    "fusion": 4_194_304,
    "readout": 1_048_576,
    "temporal": 6_422_528,
    "goal": 65_536,
    "auxiliary": 65_536,
    "action": 368_640,
}


class ParameterInventory(TypedDict):
    """Counts for the registered architecture.

    Notes:
        Matrix counts exclude normalizers and learned queries.

    Attributes:
        version (str): Registered model version.
        modules (dict[str, int]): Trainable parameter counts by module.
        trainable (int): Total trainable parameter count.
        matrices (dict[str, int]): Matrix parameter counts by module.
        matrix_total (int): Total matrix parameter count.
        tensors (int): Number of trainable tensors.
        frozen_parameters (int): Number of frozen parameters, always zero.
    """

    version: str
    modules: dict[str, int]
    trainable: int
    matrices: dict[str, int]
    matrix_total: int
    tensors: int
    frozen_parameters: int


def trainable_shapes() -> dict[str, tuple[int, ...]]:
    """List the only parameters that may be updated, including all normalizers."""
    shapes: dict[str, tuple[int, ...]] = {
        "vision.projection.weight": (WIDTH, CHANNELS[-1]),
        "goal.weight": (WIDTH, FEATURES),
        "auxiliary.weight": (WIDTH, FEATURES),
        "readout.queries": (READOUTS, WIDTH),
        "readout.norm.weight": (READOUTS * WIDTH,),
        "readout.projection.weight": (WIDTH, READOUTS * WIDTH),
        "temporal.norm.weight": (WIDTH,),
        "action.weight": (CLASSES, WIDTH),
    }
    for i, (src, dst) in enumerate(pairwise(CHANNELS)):
        prefix = f"vision.levels.{i}"
        shapes[prefix + ".0.weight"] = (dst, src, 5, 5)
        for name in ("weight", "bias"):
            shapes[f"{prefix}.2.{name}"] = (dst,)
    for name, hidden in (
        ("fusion", 2048),
        ("temporal.layers.0", 1408),
        ("temporal.layers.1", 1408),
    ):
        shapes[f"{name}.attention_norm.weight"] = (WIDTH,)
        shapes[f"{name}.qkv.weight"] = (3 * WIDTH, WIDTH)
        shapes[f"{name}.out.weight"] = (WIDTH, WIDTH)
        shapes[f"{name}.mlp_norm.weight"] = (WIDTH,)
        shapes[f"{name}.gate_up.weight"] = (2 * hidden, WIDTH)
        shapes[f"{name}.down.weight"] = (WIDTH, hidden)
    return shapes


def inventory(shapes: Mapping[str, tuple[int, ...]]) -> ParameterInventory:
    """Require an exact whitelist before assigning a parameter to an optimizer."""
    if shapes != trainable_shapes():
        raise ValueError("unexpected N1 parameter names or shapes")
    return parameter_counts(shapes)


def parameter_counts(shapes: Mapping[str, tuple[int, ...]]) -> ParameterInventory:
    """Summarize the registered shapes against the fixed matrix budget."""
    modules: Counter[str] = Counter()
    matrices: Counter[str] = Counter()
    for name, shape in shapes.items():
        group = name.split(".", 1)[0]
        modules[group] += prod(shape)
        if len(shape) >= 2 and name.endswith(".weight"):
            matrices[group] += prod(shape)
    if matrices != MATRICES:
        raise ValueError("N1 matrices differ from the registered architecture")
    return ParameterInventory(
        version=MODEL_VERSION,
        modules=dict(modules),
        trainable=modules.total(),
        matrices=dict(matrices),
        matrix_total=matrices.total(),
        tensors=len(shapes),
        frozen_parameters=0,
    )
