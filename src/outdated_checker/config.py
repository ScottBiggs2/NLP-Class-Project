"""Paths and per-library configuration."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

# src/outdated_checker/config.py -> repo root (valid for editable installs)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_RULES = CONFIG_DIR / "rules_seed.json"
DEFAULT_NUDGES = CONFIG_DIR / "nudges.yaml"


class LibraryConfig(BaseModel):
    name: str
    import_name: str | None = None  # defaults to name
    old_version: str
    new_version: str = "latest"
    aliases: dict[str, str] = Field(default_factory=dict)


def load_libraries(path: Path = CONFIG_DIR / "libraries.yaml") -> dict[str, LibraryConfig]:
    raw = yaml.safe_load(path.read_text())["libraries"]
    return {name: LibraryConfig(name=name, **cfg) for name, cfg in raw.items()}


class Nudge(BaseModel):
    """A sentence appended to a question to steer the model toward an API area that has seen
    deprecations/removals. The text must read naturally; it must not name a deprecated API."""

    id: str
    text: str


def load_nudges(path: Path = DEFAULT_NUDGES) -> list[Nudge]:
    return [Nudge(**n) for n in yaml.safe_load(path.read_text())["nudges"]]
