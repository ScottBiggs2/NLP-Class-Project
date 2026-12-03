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


class LibraryConfig(BaseModel):
    name: str
    import_name: str | None = None  # defaults to name
    old_version: str
    new_version: str = "latest"
    aliases: dict[str, str] = Field(default_factory=dict)


def load_libraries(path: Path = CONFIG_DIR / "libraries.yaml") -> dict[str, LibraryConfig]:
    raw = yaml.safe_load(path.read_text())["libraries"]
    return {name: LibraryConfig(name=name, **cfg) for name, cfg in raw.items()}
