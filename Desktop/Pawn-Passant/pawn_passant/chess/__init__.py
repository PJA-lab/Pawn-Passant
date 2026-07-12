"""Chess representation package."""

from pawn_passant.chess.board_encoder import NUM_PLANES, encode_board
from pawn_passant.chess.game_result import (
    GameOutcome,
    TerminationReason,
    get_termination_reason,
    outcome_from_board,
    value_for_player,
)
from pawn_passant.chess.legal_moves import (
    create_legal_move_mask,
    mask_policy_logits,
    policy_from_logits,
    select_move_from_policy,
)
from pawn_passant.chess.move_encoder import (
    ACTION_SPACE_SIZE,
    decode_move,
    encode_move,
)

__all__ = [
    "ACTION_SPACE_SIZE",
    "NUM_PLANES",
    "GameOutcome",
    "TerminationReason",
    "create_legal_move_mask",
    "decode_move",
    "encode_board",
    "encode_move",
    "get_termination_reason",
    "mask_policy_logits",
    "outcome_from_board",
    "policy_from_logits",
    "select_move_from_policy",
    "value_for_player",
]
