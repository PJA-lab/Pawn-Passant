"""Bounded replay buffer with disk persistence."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch

from pawn_passant.chess.board_encoder import NUM_PLANES
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE
from pawn_passant.exceptions import InvalidTrainingDataError, ReplayBufferEmptyError
from pawn_passant.training.experience import TrainingExperience


class ReplayBuffer:
    """FIFO replay buffer with random sampling."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise InvalidTrainingDataError(
                f"Replay buffer capacity must be positive, got {capacity}"
            )
        self.capacity = capacity
        self._experiences: deque[TrainingExperience] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._experiences)

    @property
    def size(self) -> int:
        return len(self._experiences)

    def append(self, experience: TrainingExperience) -> None:
        experience.validate()
        self._experiences.append(experience)

    def extend(self, experiences: list[TrainingExperience]) -> None:
        for exp in experiences:
            self.append(exp)

    def sample(self, batch_size: int) -> list[TrainingExperience]:
        if batch_size <= 0:
            raise InvalidTrainingDataError(f"Batch size must be positive, got {batch_size}")
        if len(self._experiences) == 0:
            raise ReplayBufferEmptyError("Cannot sample from empty replay buffer")
        if batch_size > len(self._experiences):
            raise InvalidTrainingDataError(
                f"Batch size {batch_size} exceeds buffer size {len(self._experiences)}"
            )

        indices = np.random.choice(len(self._experiences), size=batch_size, replace=False)
        return [self._experiences[i] for i in indices]

    def to_batch_tensors(self, experiences: list[TrainingExperience]) -> tuple[torch.Tensor, ...]:
        """Convert experiences to training batch tensors."""
        board_states = torch.tensor(
            np.stack([e.board_state for e in experiences]),
            dtype=torch.float32,
        )
        policy_targets = torch.tensor(
            np.stack([e.policy_target for e in experiences]),
            dtype=torch.float32,
        )
        value_targets = torch.tensor(
            [e.value_target for e in experiences],
            dtype=torch.float32,
        ).unsqueeze(1)
        return board_states, policy_targets, value_targets

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "capacity": self.capacity,
            "size": len(self._experiences),
            "board_states": np.stack([e.board_state for e in self._experiences])
            if self._experiences
            else np.empty((0, NUM_PLANES, 8, 8), dtype=np.float32),
            "policy_targets": np.stack([e.policy_target for e in self._experiences])
            if self._experiences
            else np.empty((0, ACTION_SPACE_SIZE), dtype=np.float32),
            "value_targets": np.array(
                [e.value_target for e in self._experiences], dtype=np.float32
            ),
            "move_numbers": np.array([e.move_number for e in self._experiences], dtype=np.int32),
            "game_ids": [e.game_id for e in self._experiences],
            "players_to_move": np.array(
                [e.player_to_move for e in self._experiences], dtype=np.bool_
            ),
        }
        np.savez_compressed(
            path,
            capacity=data["capacity"],
            size=data["size"],
            board_states=data["board_states"],
            policy_targets=data["policy_targets"],
            value_targets=data["value_targets"],
            move_numbers=data["move_numbers"],
            players_to_move=data["players_to_move"],
        )
        meta_path = path.with_suffix(".meta.json")
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump({"capacity": self.capacity, "game_ids": data["game_ids"]}, f)

    @classmethod
    def load(cls, path: Path) -> ReplayBuffer:
        meta_path = path.with_suffix(".meta.json")
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        buffer = cls(capacity=meta["capacity"])
        data = np.load(path)

        size = int(data["size"])
        if size == 0:
            return buffer

        for i in range(size):
            exp = TrainingExperience(
                board_state=data["board_states"][i],
                policy_target=data["policy_targets"][i],
                value_target=float(data["value_targets"][i]),
                move_number=int(data["move_numbers"][i]),
                game_id=meta["game_ids"][i],
                player_to_move=bool(data["players_to_move"][i]),
            )
            buffer.append(exp)

        return buffer
