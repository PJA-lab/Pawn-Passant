"""Game result and outcome utilities."""

from dataclasses import dataclass
from enum import StrEnum

import chess


class TerminationReason(StrEnum):
    """Reason a chess game ended."""

    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    SEVENTY_FIVE_MOVE_RULE = "seventy_five_move_rule"
    FIVEFOLD_REPETITION = "fivefold_repetition"
    MAX_PLIES = "max_plies"
    RESIGNATION = "resignation"
    ONGOING = "ongoing"


@dataclass(frozen=True)
class GameOutcome:
    """Final game outcome."""

    result: str  # "1-0", "0-1", "1/2-1/2"
    termination: TerminationReason
    winner: chess.Color | None  # None for draw


def get_termination_reason(
    board: chess.Board, max_plies_reached: bool = False
) -> TerminationReason:
    """Determine why a game ended."""
    if max_plies_reached:
        return TerminationReason.MAX_PLIES
    if board.is_checkmate():
        return TerminationReason.CHECKMATE
    if board.is_stalemate():
        return TerminationReason.STALEMATE
    if board.is_insufficient_material():
        return TerminationReason.INSUFFICIENT_MATERIAL
    if board.is_seventyfive_moves():
        return TerminationReason.SEVENTY_FIVE_MOVE_RULE
    if board.is_fivefold_repetition():
        return TerminationReason.FIVEFOLD_REPETITION
    return TerminationReason.ONGOING


def outcome_from_board(
    board: chess.Board,
    max_plies_reached: bool = False,
) -> GameOutcome:
    """Compute game outcome from board state."""
    termination = get_termination_reason(board, max_plies_reached)

    if termination == TerminationReason.MAX_PLIES:
        return GameOutcome(result="1/2-1/2", termination=termination, winner=None)

    if board.is_checkmate():
        winner = not board.turn
        result = "1-0" if winner == chess.WHITE else "0-1"
        return GameOutcome(result=result, termination=termination, winner=winner)

    if board.is_game_over(claim_draw=True):
        return GameOutcome(result="1/2-1/2", termination=termination, winner=None)

    return GameOutcome(result="*", termination=TerminationReason.ONGOING, winner=None)


def value_for_player(outcome: GameOutcome, player: chess.Color) -> float:
    """Return value target from perspective of player to move in a stored state."""
    if outcome.winner is None:
        return 0.0
    if outcome.winner == player:
        return 1.0
    return -1.0
