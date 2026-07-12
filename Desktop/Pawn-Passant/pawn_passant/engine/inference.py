"""Neural network inference utilities."""

import torch

import chess
from pawn_passant.chess.board_encoder import encode_board
from pawn_passant.chess.legal_moves import create_legal_move_mask, policy_from_logits
from pawn_passant.engine.neural_network import PolicyValueNetwork
from pawn_passant.utils.device import get_device


class NetworkInference:
    """Wrapper for batched and single-position network inference."""

    def __init__(self, model: PolicyValueNetwork, device: torch.device | None = None) -> None:
        self.model = model
        self.device = device or get_device()
        self.model.to(self.device)
        self.model.eval()

    def evaluate_position(
        self,
        board: chess.Board,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate a single position.

        Returns:
            policy_logits, legal_policy, value (scalar from current player perspective)
        """
        board_tensor = encode_board(board).unsqueeze(0).to(self.device)
        legal_mask = create_legal_move_mask(board).to(self.device)

        with torch.no_grad():
            policy_logits, value = self.model(board_tensor)
            policy_logits = policy_logits.squeeze(0)
            value = value.squeeze()

        if legal_mask.any():
            legal_policy = policy_from_logits(policy_logits, legal_mask)
        else:
            legal_policy = torch.zeros_like(policy_logits)

        return policy_logits, legal_policy, value

    def evaluate_positions_batch(
        self,
        boards: list[chess.Board],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate a batch of positions."""
        tensors = torch.stack([encode_board(b) for b in boards]).to(self.device)

        with torch.no_grad():
            policy_logits, values = self.model(tensors)

        return policy_logits, values.squeeze(-1)
