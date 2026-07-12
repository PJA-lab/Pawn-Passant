"""Integration tests for training."""

import numpy as np
import torch
from pawn_passant.chess.board_encoder import NUM_PLANES
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE
from pawn_passant.engine.neural_network import NetworkConfig, PolicyValueNetwork
from pawn_passant.training.experience import TrainingExperience
from pawn_passant.training.replay_buffer import ReplayBuffer
from pawn_passant.training.trainer import Trainer


def _make_buffer(size: int = 8) -> ReplayBuffer:
    buffer = ReplayBuffer(100)
    for i in range(size):
        policy = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
        policy[i % ACTION_SPACE_SIZE] = 1.0
        buffer.append(
            TrainingExperience(
                board_state=np.random.randn(NUM_PLANES, 8, 8).astype(np.float32),
                policy_target=policy,
                value_target=float(i % 3 - 1),
                move_number=i + 1,
                game_id=f"g{i}",
                player_to_move=True,
            )
        )
    return buffer


def test_one_training_batch() -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    model = PolicyValueNetwork(config)
    params_before = [p.clone() for p in model.parameters()]

    trainer = Trainer(model, learning_rate=0.01)
    metrics = trainer.train_epoch(_make_buffer(), batch_size=4)

    assert metrics.batch_count >= 1
    assert metrics.total_loss >= 0
    changed = any(
        not torch.allclose(b, a) for a, b in zip(params_before, model.parameters(), strict=True)
    )
    assert changed


def test_finite_losses() -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    model = PolicyValueNetwork(config)
    trainer = Trainer(model)
    metrics = trainer.train_epoch(_make_buffer(), batch_size=4)
    assert np.isfinite(metrics.total_loss)
    assert np.isfinite(metrics.policy_loss)
    assert np.isfinite(metrics.value_loss)


def test_gradient_clipping() -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    model = PolicyValueNetwork(config)
    trainer = Trainer(model, gradient_clip_norm=0.5)
    trainer.train_epoch(_make_buffer(), batch_size=4)
