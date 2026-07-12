"""Application exceptions."""


class PawnPassantError(Exception):
    """Base exception for Pawn Passant."""


class InvalidBoardEncodingError(PawnPassantError):
    """Raised when board encoding fails."""


class InvalidMoveEncodingError(PawnPassantError):
    """Raised when move encoding or decoding fails."""


class IllegalMoveError(PawnPassantError):
    """Raised when an illegal move is attempted."""


class TerminalPositionError(PawnPassantError):
    """Raised when move selection is attempted in a terminal position."""


class CheckpointNotFoundError(PawnPassantError):
    """Raised when a requested checkpoint does not exist."""


class CheckpointCompatibilityError(PawnPassantError):
    """Raised when a checkpoint is incompatible with current architecture."""


class ReplayBufferEmptyError(PawnPassantError):
    """Raised when sampling from an empty replay buffer."""


class InvalidTrainingDataError(PawnPassantError):
    """Raised when training data is invalid."""


class ModelEvaluationError(PawnPassantError):
    """Raised when model evaluation fails."""


class GameNotFoundError(PawnPassantError):
    """Raised when a game is not found in the store."""


class InvalidConfigurationError(PawnPassantError):
    """Raised when configuration is invalid."""
