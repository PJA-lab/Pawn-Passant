"""Evaluate latest candidate against best model."""

from pawn_passant.config.logging import configure_logging, get_logger
from pawn_passant.config.settings import get_settings
from pawn_passant.training.checkpoint_manager import CheckpointManager
from pawn_passant.training.evaluator import create_evaluator_from_models
from pawn_passant.utils.random_seed import set_random_seed

logger = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    set_random_seed(settings.random_seed)

    manager = CheckpointManager(settings.model_directory)
    best_model, _, _ = manager.load_best()

    candidates = sorted(manager.candidate_dir.glob("*.pt"))
    if not candidates:
        print("No candidate checkpoints found. Run train_model first.")
        return

    candidate_path = candidates[-1]
    candidate_model, _, _ = manager.load_checkpoint(candidate_path)

    evaluator = create_evaluator_from_models(
        candidate_model,
        best_model,
        c_puct=settings.mcts_c_puct,
        max_plies=settings.max_game_plies,
    )

    result = evaluator.evaluate(
        num_games=settings.evaluation_games,
        mcts_simulations=settings.mcts_simulations_evaluation,
        promotion_threshold=settings.promotion_score_threshold,
    )

    evaluator.save_evaluation(result, settings.sample_games_dir)

    print(f"Score rate: {result.score_rate:.3f}")
    print(
        f"Wins: {result.candidate_wins}, Losses: {result.candidate_losses}, Draws: {result.draws}"
    )
    print(f"Promoted: {result.promoted}")

    if result.promoted:
        manager.promote_candidate(candidate_path)
        print("Candidate promoted to best.")


if __name__ == "__main__":
    main()
