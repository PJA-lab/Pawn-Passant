"""Unit tests for legal move masking."""

import pytest
import torch
from pawn_passant.chess.legal_moves import (
    create_legal_move_mask,
    policy_from_logits,
)
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE
from pawn_passant.exceptions import TerminalPositionError

import chess


def test_initial_position_legal_moves() -> None:
    board = chess.Board()
    mask = create_legal_move_mask(board)
    assert mask.sum().item() == 20


def test_illegal_moves_masked() -> None:
    board = chess.Board()
    logits = torch.randn(ACTION_SPACE_SIZE)
    mask = create_legal_move_mask(board)
    probs = policy_from_logits(logits, mask)
    assert (probs[~mask] == 0).all()


def test_legal_probabilities_normalize() -> None:
    board = chess.Board()
    logits = torch.randn(ACTION_SPACE_SIZE)
    mask = create_legal_move_mask(board)
    probs = policy_from_logits(logits, mask)
    assert abs(probs[mask].sum().item() - 1.0) < 1e-5


def test_check_position() -> None:
    board = chess.Board("rnb1kbnr/pppp1ppp/4p3/8/6Pq/8/PPPPPPPP/RNBQKBNR w KQkq - 1 3")
    mask = create_legal_move_mask(board)
    assert mask.sum().item() > 0


def test_promotion_position() -> None:
    board = chess.Board("8/P7/8/8/8/8/8/4k2K w - - 0 1")
    mask = create_legal_move_mask(board)
    assert mask.sum().item() >= 4


def test_terminal_position() -> None:
    board = chess.Board("rnb1kbnr/pppp1ppp/4p3/8/6Pq/5P2/PPPPP2P/RNBQKB1R w KQkq - 0 3")
    assert board.is_checkmate()
    mask = create_legal_move_mask(board)
    assert mask.sum() == 0

    with pytest.raises(TerminalPositionError):
        policy_from_logits(torch.randn(ACTION_SPACE_SIZE), mask)
