"""Initialize a random starting model checkpoint."""

from pawn_passant.config.logging import configure_logging, get_logger
from pawn_passant.config.settings import get_settings
from pawn_passant.engine.neural_network import NetworkConfig
from pawn_passant.training.checkpoint_manager import CheckpointManager
from pawn_passant.utils.random_seed import set_random_seed

logger = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    set_random_seed(settings.random_seed)

    config = NetworkConfig(
        channels=settings.model_channels,
        residual_blocks=settings.residual_blocks,
    )
    manager = CheckpointManager(settings.model_directory, config)

    if manager.best_exists():
        logger.info("Best model already exists at %s", manager.best_checkpoint_path)
        print(f"Best model already exists: {manager.best_checkpoint_path}")
        return

    path = manager.initialize_model(random_seed=settings.random_seed)
    print(f"Initialized random model: {path}")


if __name__ == "__main__":
    main()
