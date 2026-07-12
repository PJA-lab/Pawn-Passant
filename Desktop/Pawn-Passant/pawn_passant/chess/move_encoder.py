"""Fixed action-space move encoding and decoding.

Action space: 64 source squares × 64 destination squares × 5 promotion states
= 20,480 possible actions.

Promotion states: no promotion, knight, bishop, rook, queen.
Castling is represented as normal king moves (e.g. e1g1).
"""

import chess
from pawn_passant.exceptions import InvalidMoveEncodingError

NUM_SQUARES = 64
NUM_PROMOTIONS = 5
ACTION_SPACE_SIZE = NUM_SQUARES * NUM_SQUARES * NUM_PROMOTIONS

PROMOTION_PIECES: list[chess.PieceType | None] = [
    None,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
]

PROMOTION_INDEX: dict[chess.PieceType | None, int] = {
    None: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
}


def _promotion_type(move: chess.Move) -> chess.PieceType | None:
    """Return promotion piece type or None."""
    if not move.promotion:
        return None
    return chess.PieceType(move.promotion)


def encode_move(move: chess.Move) -> int:
    """Encode a chess move as a single action index."""
    from_sq = move.from_square
    to_sq = move.to_square
    promo_idx = PROMOTION_INDEX[_promotion_type(move)]
    return (from_sq * NUM_SQUARES + to_sq) * NUM_PROMOTIONS + promo_idx


def decode_move(action_index: int, board: chess.Board) -> chess.Move:
    """Decode an action index into a chess move for the given board."""
    if action_index < 0 or action_index >= ACTION_SPACE_SIZE:
        raise InvalidMoveEncodingError(
            f"Action index {action_index} out of range [0, {ACTION_SPACE_SIZE})"
        )

    promo_idx = action_index % NUM_PROMOTIONS
    remaining = action_index // NUM_PROMOTIONS
    to_sq = remaining % NUM_SQUARES
    from_sq = remaining // NUM_SQUARES
    promotion = PROMOTION_PIECES[promo_idx]

    move = chess.Move(from_sq, to_sq, promotion=promotion)
    if move not in board.legal_moves:
        raise InvalidMoveEncodingError(
            f"Decoded move {move.uci()} is not legal in position {board.fen()}"
        )
    return move


def action_index_to_uci(action_index: int) -> str:
    """Convert action index to UCI string without board validation."""
    promo_idx = action_index % NUM_PROMOTIONS
    remaining = action_index // NUM_PROMOTIONS
    to_sq = remaining % NUM_SQUARES
    from_sq = remaining // NUM_SQUARES
    promotion = PROMOTION_PIECES[promo_idx]
    move = chess.Move(from_sq, to_sq, promotion=promotion)
    return move.uci()
