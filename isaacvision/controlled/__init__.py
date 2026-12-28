"""Linux controlled single-player capture and reproducibility tools.

Use ``python -m isaacvision.controlled`` for recipe, capture and audit commands.
``release.release_policy`` binds the verified results to the shared dataset API.
"""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]
CONFIG = ROOT / "configs" / "controlled"
