"""Unit tests for board encoding."""

import torch
from pawn_passant.chess.board_encoder import (
    NUM_PLANES,
    PLANE_BLACK_KINGSIDE_CASTLING,
    PLANE_EN_PASSANT,
    PLANE_HALFMOVE_CLOCK,
    PLANE_MOVE_COUNT,
    PLANE_SIDE_TO_MOVE,
    PLANE_WHITE_KINGSIDE_CASTLING,
    encode_board,
)

import chess


def test_initial_position_shape_and_dtype() -> None:
    board = chess.Board()
    encoded = encode_board(board)
    assert encoded.shape == (NUM_PLANES, 8, 8)
    assert encoded.dtype == torch.float32


def test_side_to_move_plane() -> None:
    board = chess.Board()
    encoded = encode_board(board)
    assert encoded[PLANE_SIDE_TO_MOVE].unique().item() == 1.0

    board.turn = chess.BLACK
    encoded = encode_board(board)
    assert encoded[PLANE_SIDE_TO_MOVE].unique().item() == 0.0


def test_piece_planes_initial_position() -> None:
    board = chess.Board()
    encoded = encode_board(board)
    assert encoded[0].sum() == 8  # white pawns
    assert encoded[6].sum() == 8  # black pawns
    assert encoded[5, 0, 4] == 1.0  # white king on e1
    assert encoded[11, 7, 4] == 1.0  # black king on e8


def test_castling_rights() -> None:
    board = chess.Board()
    encoded = encode_board(board)
    assert encoded[PLANE_WHITE_KINGSIDE_CASTLING].unique().item() == 1.0
    assert encoded[PLANE_BLACK_KINGSIDE_CASTLING].unique().item() == 1.0

    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    board.set_castling_fen("-")
    encoded = encode_board(board)
    assert encoded[PLANE_WHITE_KINGSIDE_CASTLING].sum() == 0.0


def test_en_passant_plane() -> None:
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    encoded = encode_board(board)
    assert encoded[PLANE_EN_PASSANT, 2, 4] == 1.0


def test_halfmove_and_move_count_normalization() -> None:
    board = chess.Board()
    board.halfmove_clock = 50
    board.fullmove_number = 100
    encoded = encode_board(board)
    assert 0.0 < encoded[PLANE_HALFMOVE_CLOCK].unique().item() <= 1.0
    assert 0.0 < encoded[PLANE_MOVE_COUNT].unique().item() <= 1.0
