"""Chess board state encoding into feature planes.

Perspective: rank 0 corresponds to chess rank 1 (White's back rank),
file 0 corresponds to file a. This is the standard python-chess orientation
with White at the bottom of the printed board.
"""

import torch

import chess
from pawn_passant.exceptions import InvalidBoardEncodingError

NUM_PLANES = 20
BOARD_SIZE = 8

PIECE_PLANE_ORDER: list[tuple[chess.Color, chess.PieceType]] = [
    (chess.WHITE, chess.PAWN),
    (chess.WHITE, chess.KNIGHT),
    (chess.WHITE, chess.BISHOP),
    (chess.WHITE, chess.ROOK),
    (chess.WHITE, chess.QUEEN),
    (chess.WHITE, chess.KING),
    (chess.BLACK, chess.PAWN),
    (chess.BLACK, chess.KNIGHT),
    (chess.BLACK, chess.BISHOP),
    (chess.BLACK, chess.ROOK),
    (chess.BLACK, chess.QUEEN),
    (chess.BLACK, chess.KING),
]

# Metadata plane indices (after 12 piece planes)
PLANE_SIDE_TO_MOVE = 12
PLANE_WHITE_KINGSIDE_CASTLING = 13
PLANE_WHITE_QUEENSIDE_CASTLING = 14
PLANE_BLACK_KINGSIDE_CASTLING = 15
PLANE_BLACK_QUEENSIDE_CASTLING = 16
PLANE_EN_PASSANT = 17
PLANE_HALFMOVE_CLOCK = 18
PLANE_MOVE_COUNT = 19

MAX_HALFMOVE_CLOCK = 100.0
MAX_MOVE_COUNT = 500.0


def _square_to_coords(square: int) -> tuple[int, int]:
    """Convert python-chess square index to (rank, file) tensor coordinates."""
    return chess.square_rank(square), chess.square_file(square)


def encode_board(board: chess.Board) -> torch.Tensor:
    """Encode a chess board as a float32 tensor of shape (20, 8, 8)."""
    if not isinstance(board, chess.Board):
        raise InvalidBoardEncodingError("Expected a python-chess Board instance")

    planes = torch.zeros(NUM_PLANES, BOARD_SIZE, BOARD_SIZE, dtype=torch.float32)

    for plane_idx, (color, piece_type) in enumerate(PIECE_PLANE_ORDER):
        for square in board.pieces(piece_type, color):
            rank, file = _square_to_coords(square)
            planes[plane_idx, rank, file] = 1.0

    side_value = 1.0 if board.turn == chess.WHITE else 0.0
    planes[PLANE_SIDE_TO_MOVE].fill_(side_value)

    if board.has_kingside_castling_rights(chess.WHITE):
        planes[PLANE_WHITE_KINGSIDE_CASTLING].fill_(1.0)
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[PLANE_WHITE_QUEENSIDE_CASTLING].fill_(1.0)
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[PLANE_BLACK_KINGSIDE_CASTLING].fill_(1.0)
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[PLANE_BLACK_QUEENSIDE_CASTLING].fill_(1.0)

    if board.ep_square is not None:
        rank, file = _square_to_coords(board.ep_square)
        planes[PLANE_EN_PASSANT, rank, file] = 1.0

    halfmove_norm = min(board.halfmove_clock / MAX_HALFMOVE_CLOCK, 1.0)
    planes[PLANE_HALFMOVE_CLOCK].fill_(halfmove_norm)

    move_count_norm = min(board.fullmove_number / MAX_MOVE_COUNT, 1.0)
    planes[PLANE_MOVE_COUNT].fill_(move_count_norm)

    return planes
