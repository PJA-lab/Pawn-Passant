"""Train a candidate model from the replay buffer."""

from pawn_passant.config.logging import configure_logging, get_logger
from pawn_passant.config.settings import get_settings
from pawn_passant.training.checkpoint_manager import CheckpointManager
from pawn_passant.training.replay_buffer import ReplayBuffer
from pawn_passant.training.trainer import Trainer
from pawn_passant.utils.random_seed import set_random_seed

logger = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    set_random_seed(settings.random_seed)

    manager = CheckpointManager(settings.model_directory)
    model, metadata, _ = manager.load_best()

    buffer_path = settings.replay_buffer_dir / "replay_buffer.npz"
    if not buffer_path.exists():
        print("No replay buffer found. Run self-play first.")
        return

    buffer = ReplayBuffer.load(buffer_path)
    trainer = Trainer(
        model,
        learning_rate=settings.learning_rate,
        weight_decay=settings.weight_decay,
        gradient_clip_norm=settings.gradient_clip_norm,
    )

    iteration = (metadata.training_iteration if metadata else 0) + 1
    metrics_list = trainer.train_epochs(
        buffer,
        batch_size=settings.training_batch_size,
        epochs=settings.training_epochs,
    )

    last = metrics_list[-1]
    path = manager.save_candidate(
        model,
        training_iteration=iteration,
        random_seed=settings.random_seed,
        metrics_summary={"total_loss": last.total_loss},
        optimizer=trainer.optimizer,
    )
    print(f"Candidate saved: {path}")
    print(f"Total loss: {last.total_loss:.4f}")


if __name__ == "__main__":
    main()
