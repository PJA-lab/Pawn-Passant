"""Unit tests for move encoding."""

import pytest
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE, decode_move, encode_move
from pawn_passant.exceptions import InvalidMoveEncodingError

import chess


def test_normal_move_round_trip() -> None:
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    idx = encode_move(move)
    decoded = decode_move(idx, board)
    assert decoded == move


def test_capture_round_trip() -> None:
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
    move = chess.Move.from_uci("e4d5")
    idx = encode_move(move)
    assert decode_move(idx, board) == move


def test_castling_round_trip() -> None:
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    move = chess.Move.from_uci("e1g1")
    idx = encode_move(move)
    assert decode_move(idx, board) == move


def test_en_passant_round_trip() -> None:
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    board.push(chess.Move.from_uci("d7d5"))
    move = chess.Move.from_uci("e4d5")
    idx = encode_move(move)
    assert decode_move(idx, board) == move


@pytest.mark.parametrize(
    "promo",
    ["q", "r", "b", "n"],
)
def test_promotion_round_trip(promo: str) -> None:
    board = chess.Board("8/P7/8/8/8/8/8/4k2K w - - 0 1")
    move = chess.Move.from_uci(f"a7a8{promo}")
    idx = encode_move(move)
    assert decode_move(idx, board) == move


def test_invalid_action_index() -> None:
    board = chess.Board()
    with pytest.raises(InvalidMoveEncodingError):
        decode_move(ACTION_SPACE_SIZE, board)


def test_illegal_decoded_move() -> None:
    board = chess.Board()
    with pytest.raises(InvalidMoveEncodingError):
        decode_move(encode_move(chess.Move.from_uci("a1a8")), board)
