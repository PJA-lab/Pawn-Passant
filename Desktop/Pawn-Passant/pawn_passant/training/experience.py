"""Training experience data model."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from pawn_passant.chess.board_encoder import NUM_PLANES
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE
from pawn_passant.exceptions import InvalidTrainingDataError


@dataclass
class TrainingExperience:
    """Single self-play training experience."""

    board_state: np.ndarray  # shape (NUM_PLANES, 8, 8)
    policy_target: np.ndarray  # shape (ACTION_SPACE_SIZE,)
    value_target: float
    move_number: int
    game_id: str
    player_to_move: bool  # True = white, False = black

    def validate(self) -> None:
        """Validate experience data shapes and values."""
        if self.board_state.shape != (NUM_PLANES, 8, 8):
            raise InvalidTrainingDataError(
                f"board_state shape {self.board_state.shape} != ({NUM_PLANES}, 8, 8)"
            )
        if self.policy_target.shape != (ACTION_SPACE_SIZE,):
            raise InvalidTrainingDataError(
                f"policy_target shape {self.policy_target.shape} != ({ACTION_SPACE_SIZE},)"
            )
        policy_sum = float(self.policy_target.sum())
        if policy_sum > 0 and not (0.99 <= policy_sum <= 1.01):
            raise InvalidTrainingDataError(f"policy_target sum {policy_sum} not ~1.0")
        if not -1.0 <= self.value_target <= 1.0:
            raise InvalidTrainingDataError(f"value_target {self.value_target} out of [-1, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingExperience":
        exp = cls(
            board_state=np.array(data["board_state"], dtype=np.float32),
            policy_target=np.array(data["policy_target"], dtype=np.float32),
            value_target=float(data["value_target"]),
            move_number=int(data["move_number"]),
            game_id=str(data["game_id"]),
            player_to_move=bool(data["player_to_move"]),
        )
        exp.validate()
        return exp
