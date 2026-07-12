"""API dependencies."""

from pawn_passant.config.settings import get_settings
from pawn_passant.training.checkpoint_manager import CheckpointManager


def get_checkpoint_manager() -> CheckpointManager:
    settings = get_settings()
    return CheckpointManager(settings.model_directory)
