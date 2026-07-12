"""Serialization helpers."""

import json
from pathlib import Path
from typing import Any


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save a dictionary as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, default=str)


def load_json(path: Path) -> dict[str, Any]:
    """Load JSON from a file."""
    with path.open("r", encoding="utf-8") as file:
        data: dict[str, Any] = json.load(file)
        return data
