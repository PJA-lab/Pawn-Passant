"""Unit tests for checkpoint manager."""

from pathlib import Path

import pytest
from pawn_passant.engine.neural_network import NetworkConfig, PolicyValueNetwork
from pawn_passant.exceptions import CheckpointCompatibilityError, CheckpointNotFoundError
from pawn_passant.training.checkpoint_manager import CheckpointManager


def test_initialize_and_load(tmp_path: Path) -> None:
    manager = CheckpointManager(
        tmp_path / "models",
        NetworkConfig(channels=16, residual_blocks=1),
    )
    manager.initialize_model(random_seed=42)
    assert manager.best_exists()
    loaded, meta, _ = manager.load_best()
    assert meta.random_seed == 42


def test_save_candidate_and_promote(tmp_path: Path) -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    manager = CheckpointManager(tmp_path / "models", config)
    manager.initialize_model()

    candidate_path = manager.save_candidate(
        PolicyValueNetwork(config),
        training_iteration=1,
        random_seed=42,
    )
    assert candidate_path.exists()

    manager.promote_candidate(candidate_path)
    _, meta, _ = manager.load_best()
    assert meta.training_iteration == 1


def test_missing_checkpoint_raises(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path / "models")
    with pytest.raises(CheckpointNotFoundError):
        manager.load_best()


def test_config_mismatch_raises(tmp_path: Path) -> None:
    config1 = NetworkConfig(channels=16, residual_blocks=1)
    manager = CheckpointManager(tmp_path / "models", config1)
    model = PolicyValueNetwork(config1)
    path = manager.save_candidate(model, training_iteration=1, random_seed=42)

    config2 = NetworkConfig(channels=32, residual_blocks=2)
    manager2 = CheckpointManager(tmp_path / "models2", config2)
    with pytest.raises(CheckpointCompatibilityError):
        manager2.load_checkpoint(path)
