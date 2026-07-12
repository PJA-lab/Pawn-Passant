"""Run a complete training cycle."""

import argparse

from pawn_passant.config.logging import configure_logging
from pawn_passant.config.settings import get_settings
from pawn_passant.training.training_pipeline import TrainingPipeline
from pawn_passant.utils.random_seed import set_random_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run training cycle")
    parser.add_argument("--iteration", type=int, default=1)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings)
    set_random_seed(settings.random_seed)

    pipeline = TrainingPipeline(settings)
    metrics = pipeline.run_cycle(iteration=args.iteration)
    pipeline.print_summary(metrics)


if __name__ == "__main__":
    main()
