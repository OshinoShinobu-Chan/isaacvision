"""Compose an environment and the configured training stage in one immutable snapshot."""

from dataclasses import dataclass
from pathlib import Path

from isaacvision.gym.config import Config as GymConfig
from isaacvision.gym.config.settings import SECTIONS, environment
from isaacvision.pretrain.config import Settings, resolve_setting

from .loader import load_sections


@dataclass(frozen=True, slots=True, kw_only=True)
class Config(GymConfig):
    """Validated project settings for one run, also accepted by the Gym API.

    Notes:
        File locations are relative to their declaring layer. Only the reader or
        writer using a location inspects its current filesystem target.

    Attributes:
        pretrain (Settings): Scenario, training, storage and local dashboard settings.
    """

    pretrain: Settings


def load_config(
    path: str | Path | Config | None = None,
    *,
    hide_minimap: bool | None = None,
    action_report: str | Path | None = None,
) -> Config:
    """Load one project snapshot; never fill in missing stage settings on a running game."""
    if isinstance(path, Config):
        return path.select(hide_minimap, action_report)
    if isinstance(path, GymConfig):
        raise TypeError("expected a project snapshot, got environment settings only")
    sections = {**SECTIONS, "pretrain": (Settings, resolve_setting)}
    values = load_sections(path, sections)
    return Config(
        **environment(values, hide_minimap, action_report),
        pretrain=Settings.from_toml(values["pretrain"]),
    )
