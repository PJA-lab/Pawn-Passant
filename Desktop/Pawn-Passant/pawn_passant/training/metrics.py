"""Experiment metrics tracking."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class CycleMetrics:
    """Metrics recorded for one training cycle."""

    iteration: int
    self_play_games_completed: int = 0
    white_wins: int = 0
    black_wins: int = 0
    draws: int = 0
    average_game_length: float = 0.0
    checkmate_count: int = 0
    termination_counts: dict[str, int] = field(default_factory=dict)
    replay_buffer_size: int = 0
    total_loss: float = 0.0
    policy_loss: float = 0.0
    value_loss: float = 0.0
    evaluation_wins: int = 0
    evaluation_losses: int = 0
    evaluation_draws: int = 0
    candidate_score_rate: float = 0.0
    candidate_promoted: bool = False
    training_duration: float = 0.0
    self_play_duration: float = 0.0
    evaluation_duration: float = 0.0
    best_checkpoint_id: str = "best"
    candidate_checkpoint_id: str = ""
    internal_elo_estimate: float | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MetricsTracker:
    """Persist training cycle metrics to JSONL and CSV."""

    def __init__(self, metrics_dir: Path) -> None:
        self.metrics_dir = metrics_dir
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = metrics_dir / "metrics.jsonl"
        self.csv_path = metrics_dir / "metrics.csv"

    def record(self, metrics: CycleMetrics) -> None:
        """Append metrics to JSONL and CSV files."""
        data = metrics.to_dict()

        with self.jsonl_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(data) + "\n")

        file_exists = self.csv_path.exists()
        with self.csv_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(data.keys()))
            if not file_exists:
                writer.writeheader()
            flat_data = {**data, "termination_counts": json.dumps(data["termination_counts"])}
            writer.writerow(flat_data)

    def load_all(self) -> list[dict[str, Any]]:
        """Load all recorded metrics from JSONL."""
        if not self.jsonl_path.exists():
            return []

        records: list[dict[str, Any]] = []
        with self.jsonl_path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
