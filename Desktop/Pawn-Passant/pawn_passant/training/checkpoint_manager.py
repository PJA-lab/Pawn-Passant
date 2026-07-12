"""Checkpoint save, load, and promotion."""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch.optim.optimizer import Optimizer

from pawn_passant.config.logging import get_logger
from pawn_passant.engine.neural_network import NetworkConfig, PolicyValueNetwork
from pawn_passant.exceptions import CheckpointCompatibilityError, CheckpointNotFoundError

logger = get_logger(__name__)

BEST_CHECKPOINT_NAME = "best_model.pt"


@dataclass
class CheckpointMetadata:
    """Metadata stored with each checkpoint."""

    training_iteration: int
    architecture: dict[str, Any]
    timestamp: str
    metrics_summary: dict[str, Any]
    random_seed: int
    checkpoint_id: str


class CheckpointManager:
    """Manage model checkpoints across best, candidate, and archive directories."""

    def __init__(
        self,
        model_dir: Path,
        network_config: NetworkConfig | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.best_dir = model_dir / "best"
        self.candidate_dir = model_dir / "candidates"
        self.archive_dir = model_dir / "archive"
        self.network_config = network_config or NetworkConfig()

        for directory in (self.best_dir, self.candidate_dir, self.archive_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def best_checkpoint_path(self) -> Path:
        return self.best_dir / BEST_CHECKPOINT_NAME

    def initialize_model(
        self,
        random_seed: int = 42,
        training_iteration: int = 0,
    ) -> PolicyValueNetwork:
        """Create and save a randomly initialized model as best."""
        model = PolicyValueNetwork(self.network_config)
        self.save_best(
            model,
            training_iteration=training_iteration,
            random_seed=random_seed,
            metrics_summary={"status": "initialized"},
        )
        logger.info("Initialized random model at %s", self.best_checkpoint_path)
        return model

    def save_checkpoint(
        self,
        path: Path,
        model: PolicyValueNetwork,
        metadata: CheckpointMetadata,
        optimizer: Optimizer | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            "metadata": asdict(metadata),
            "network_config": asdict(self.network_config),
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()
        torch.save(payload, path)
        logger.info("Saved checkpoint to %s", path)

    def load_checkpoint(
        self,
        path: Path,
        model: PolicyValueNetwork | None = None,
        optimizer: Optimizer | None = None,
    ) -> tuple[PolicyValueNetwork, CheckpointMetadata, Optimizer | None]:
        if not path.exists():
            raise CheckpointNotFoundError(f"Checkpoint not found: {path}")

        payload = torch.load(path, map_location="cpu", weights_only=False)

        saved_config = payload.get("network_config", {})
        if saved_config:
            self._validate_config(saved_config)

        if model is None:
            model = PolicyValueNetwork(self.network_config)

        model.load_state_dict(payload["model_state_dict"])

        metadata_dict = payload["metadata"]
        metadata = CheckpointMetadata(**metadata_dict)

        if optimizer is not None and "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])

        logger.info("Loaded checkpoint from %s (iteration %d)", path, metadata.training_iteration)
        return model, metadata, optimizer

    def load_best(
        self,
        model: PolicyValueNetwork | None = None,
        optimizer: Optimizer | None = None,
    ) -> tuple[PolicyValueNetwork, CheckpointMetadata, Optimizer | None]:
        return self.load_checkpoint(self.best_checkpoint_path, model, optimizer)

    def save_best(
        self,
        model: PolicyValueNetwork,
        training_iteration: int,
        random_seed: int,
        metrics_summary: dict[str, Any] | None = None,
        optimizer: Optimizer | None = None,
        checkpoint_id: str = "best",
    ) -> Path:
        metadata = CheckpointMetadata(
            training_iteration=training_iteration,
            architecture=asdict(self.network_config),
            timestamp=datetime.now(UTC).isoformat(),
            metrics_summary=metrics_summary or {},
            random_seed=random_seed,
            checkpoint_id=checkpoint_id,
        )
        self.save_checkpoint(self.best_checkpoint_path, model, metadata, optimizer)
        return self.best_checkpoint_path

    def save_candidate(
        self,
        model: PolicyValueNetwork,
        training_iteration: int,
        random_seed: int,
        metrics_summary: dict[str, Any] | None = None,
        optimizer: Optimizer | None = None,
    ) -> Path:
        checkpoint_id = (
            f"candidate_{training_iteration}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
        )
        path = self.candidate_dir / f"{checkpoint_id}.pt"
        metadata = CheckpointMetadata(
            training_iteration=training_iteration,
            architecture=asdict(self.network_config),
            timestamp=datetime.now(UTC).isoformat(),
            metrics_summary=metrics_summary or {},
            random_seed=random_seed,
            checkpoint_id=checkpoint_id,
        )
        self.save_checkpoint(path, model, metadata, optimizer)
        return path

    def promote_candidate(self, candidate_path: Path) -> Path:
        """Promote candidate to best, archiving the previous best."""
        if not candidate_path.exists():
            raise CheckpointNotFoundError(f"Candidate checkpoint not found: {candidate_path}")

        if self.best_checkpoint_path.exists():
            archive_name = f"best_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.pt"
            archive_path = self.archive_dir / archive_name
            shutil.copy2(self.best_checkpoint_path, archive_path)
            logger.info("Archived previous best to %s", archive_path)

        shutil.copy2(candidate_path, self.best_checkpoint_path)
        logger.info("Promoted candidate %s to best", candidate_path)
        return self.best_checkpoint_path

    def best_exists(self) -> bool:
        return self.best_checkpoint_path.exists()

    def _validate_config(self, saved_config: dict[str, Any]) -> None:
        current = asdict(self.network_config)
        for key in ("channels", "residual_blocks", "input_planes", "action_space_size"):
            if saved_config.get(key) != current.get(key):
                raise CheckpointCompatibilityError(
                    f"Checkpoint config mismatch on '{key}': "
                    f"saved={saved_config.get(key)}, current={current.get(key)}"
                )
