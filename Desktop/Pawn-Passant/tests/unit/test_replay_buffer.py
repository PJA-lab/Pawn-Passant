"""Unit tests for replay buffer."""

from pathlib import Path

import numpy as np
import pytest
from pawn_passant.chess.board_encoder import NUM_PLANES
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE
from pawn_passant.exceptions import InvalidTrainingDataError, ReplayBufferEmptyError
from pawn_passant.training.experience import TrainingExperience
from pawn_passant.training.replay_buffer import ReplayBuffer


def _make_experience(game_id: str = "g1") -> TrainingExperience:
    policy = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
    policy[0] = 1.0
    return TrainingExperience(
        board_state=np.zeros((NUM_PLANES, 8, 8), dtype=np.float32),
        policy_target=policy,
        value_target=1.0,
        move_number=1,
        game_id=game_id,
        player_to_move=True,
    )


def test_add_and_sample() -> None:
    buffer = ReplayBuffer(10)
    for i in range(5):
        buffer.append(_make_experience(f"g{i}"))
    batch = buffer.sample(3)
    assert len(batch) == 3


def test_capacity_enforcement() -> None:
    buffer = ReplayBuffer(3)
    for i in range(5):
        buffer.append(_make_experience(f"g{i}"))
    assert len(buffer) == 3


def test_save_and_load(tmp_path: Path) -> None:
    path = tmp_path / "buffer.npz"
    buffer = ReplayBuffer(10)
    buffer.append(_make_experience())
    buffer.save(path)
    loaded = ReplayBuffer.load(path)
    assert len(loaded) == 1


def test_empty_buffer_raises() -> None:
    buffer = ReplayBuffer(10)
    with pytest.raises(ReplayBufferEmptyError):
        buffer.sample(1)


def test_invalid_sample_size() -> None:
    buffer = ReplayBuffer(10)
    buffer.append(_make_experience())
    with pytest.raises(InvalidTrainingDataError):
        buffer.sample(5)
