"""Legal move masking and policy normalization."""

import torch

import chess
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE, encode_move
from pawn_passant.exceptions import TerminalPositionError


def create_legal_move_mask(board: chess.Board) -> torch.Tensor:
    """Create a boolean mask of shape (ACTION_SPACE_SIZE,) for legal moves."""
    mask = torch.zeros(ACTION_SPACE_SIZE, dtype=torch.bool)
    if board.is_game_over(claim_draw=True):
        return mask

    for move in board.legal_moves:
        mask[encode_move(move)] = True
    return mask


def mask_policy_logits(
    policy_logits: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """Set illegal move logits to negative infinity."""
    masked = policy_logits.clone()
    masked = masked.masked_fill(~legal_mask, float("-inf"))
    return masked


def policy_from_logits(
    policy_logits: torch.Tensor,
    legal_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Apply legal-move masking and softmax to produce a probability distribution."""
    if not legal_mask.any():
        raise TerminalPositionError("Cannot compute policy for terminal position")

    masked_logits = mask_policy_logits(policy_logits, legal_mask)
    if temperature <= 0:
        probs = torch.zeros_like(masked_logits)
        legal_indices = legal_mask.nonzero(as_tuple=False).squeeze(-1)
        best_idx = masked_logits[legal_indices].argmax()
        probs[legal_indices[best_idx]] = 1.0
        return probs

    scaled = masked_logits / temperature
    probs = torch.softmax(scaled, dim=-1)
    probs = probs * legal_mask.float()
    total = probs.sum()
    if total > 0:
        probs = probs / total
    return probs


def select_move_from_policy(
    policy: torch.Tensor,
    legal_mask: torch.Tensor,
    temperature: float = 0.0,
) -> int:
    """Select an action index from a policy distribution."""
    if not legal_mask.any():
        raise TerminalPositionError("Cannot select move in terminal position")

    legal_probs = policy * legal_mask.float()
    legal_probs = legal_probs / legal_probs.sum()

    if temperature <= 0:
        return int(legal_probs.argmax().item())

    adjusted = legal_probs ** (1.0 / temperature)
    adjusted = adjusted / adjusted.sum()
    return int(torch.multinomial(adjusted, 1).item())
