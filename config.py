"""Typed configuration loader backed by YAML files in config/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
SETTINGS_PATH = CONFIG_DIR / "settings.yaml"
PROGRAMS_PATH = CONFIG_DIR / "wrapping_programs.yaml"


def resolve_path(relative_or_abs: str | Path) -> Path:
    path = Path(relative_or_abs)
    return path if path.is_absolute() else ROOT_DIR / path


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def load_settings() -> dict[str, Any]:
    return load_yaml(SETTINGS_PATH)


def load_programs() -> dict[str, Any]:
    return load_yaml(PROGRAMS_PATH)
