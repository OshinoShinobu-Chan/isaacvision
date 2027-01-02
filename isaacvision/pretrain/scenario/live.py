"""Admit a live starting draw and bind every preparation receipt to its image."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import blake2b
from time import monotonic_ns

import numpy as np

from ..observation.verify import verify_hud, visual_start
from .identity import differences, live_start
from .permissions import permissions
from .recipe import Recipe
from .schedule import Trial


def capture(
    env,
    rgb: np.ndarray,
    info: dict,
    *,
    geometry: bool = False,
    store: Callable[[np.ndarray, dict], None] | None = None,
) -> dict:
    """Read one complete frame, retaining private fields only in the audit record.

    ``store`` receives the completed record, or the partial draw if a visual
    check fails. Only completed records have a verification timestamp.
    """
    view = env.observe_public()
    audit = env.scene_evidence()
    record = dict(
        i=info["state"]["run"],
        j=info["state"]["step"],
        training_eligible=False,
        info=info,
        public=asdict(view),
        valid=list(view.valid),
        audit=audit,
        rgb=blake2b(rgb, digest_size=16).hexdigest(),
    )
    try:
        hud = verify_hud(rgb, view, info["state"], audit["player"])
        record["hud"] = hud
        record["pixels"] = visual_start(rgb, hud) if geometry else {}
        record["checked_ns"] = monotonic_ns()
    finally:
        if store is not None:
            store(rgb, record)
    return record


@dataclass(slots=True)
class Opening:
    """A checked game start, owned by the controlling process until reset.

    Notes:
        The final preparation draw is also the first task observation.
        Earlier preparation draws are never supervised. Only the separate
        public projection may cross the policy boundary.

    Attributes:
        trial (Trial): Private deterministic construction recipe.
        records (list[dict]): Initial draw plus any bounded preparation steps.
        summary (dict): Canonical state for independent matching.
        rgb (np.ndarray): Current native uint8 RGB buffer.
        allowed (tuple[int, ...]): Verified task masks in class order.
    """

    trial: Trial
    records: list[dict]
    summary: dict
    rgb: np.ndarray
    allowed: tuple[int, ...]


def capture_start(
    env,
    trial: Trial,
    *,
    store: Callable[[np.ndarray, dict], None] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Capture every preparation draw before the live actor or replay reader admits it."""
    rgb, info = env.reset(seed=trial.seed, options={"placement": trial.placement})
    records = [capture(env, rgb, info, geometry=True, store=store)]
    for key in trial.setup:
        rgb, _, _, _, info = env.step(key)
        if not info["valid"]:
            raise ValueError(f"preparation interrupted: {info.get('reason', 'boundary')}")
        records.append(capture(env, rgb, info, geometry=True, store=store))
    return rgb, records


def prepare(
    env,
    recipe: Recipe,
    trial: Trial,
    *,
    store: Callable[[np.ndarray, dict], None] | None = None,
) -> Opening:
    """Construct once and reject any unverified initial condition before a decision."""
    _, branch = trial.binding(recipe)
    allowed = permissions(branch.actions)
    rgb, records = capture_start(env, trial, store=store)
    summary = live_start(trial.placement, records)
    return Opening(trial, records, summary, rgb, allowed)


def match(left: dict, right: dict) -> None:
    """Require both complete, independently admitted opens before either player acts."""
    if not left or not right:
        raise ValueError("missing starting evidence")
    delta = differences(left, right)
    if delta:
        raise ValueError(f"starting state mismatch: {delta}")


def match_contrast(scenario: str, left: dict, right: dict) -> None:
    """Compare admitted openings belonging to the same frozen source group.

    Each opening must already agree with its assigned condition. Only the
    chest can vary within a group, and only in the verified access fields.
    """
    if scenario != "chest":
        return match(left, right)
    permitted = {
        "frames[0]." + path
        for path in (
            "hud.keys",
            "hud.golden_key",
            "pixels.golden_key",
            "audit.player.keys",
            "audit.player.golden_key",
            "public.keys",
        )
    }
    delta = {k: v for k, v in differences(left, right).items() if k not in permitted}
    if delta:
        raise ValueError(f"contrast changed unrelated starting fields: {delta}")


def match_source(references: dict[str, dict], trial: Trial, summary: dict) -> None:
    """Keep the first admitted opening; compare every later contrast to it."""
    if trial.source in references:
        match_contrast(trial.scenario, references[trial.source], summary)
    else:
        references[trial.source] = summary
