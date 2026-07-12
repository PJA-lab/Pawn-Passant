"""Run self-play games with the best model."""

import argparse

from pawn_passant.config.logging import configure_logging, get_logger
from pawn_passant.config.settings import get_settings
from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.move_selector import MoveSelector
from pawn_passant.training.checkpoint_manager import CheckpointManager
from pawn_passant.training.replay_buffer import ReplayBuffer
from pawn_passant.training.self_play import SelfPlayWorker
from pawn_passant.utils.random_seed import set_random_seed

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run self-play games")
    parser.add_argument("--games", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings)
    set_random_seed(settings.random_seed)

    manager = CheckpointManager(settings.model_directory)
    model, _, _ = manager.load_best()
    inference = NetworkInference(model)
    move_selector = MoveSelector(
        inference,
        c_puct=settings.mcts_c_puct,
        dirichlet_alpha=settings.dirichlet_alpha,
        dirichlet_epsilon=settings.dirichlet_epsilon,
    )

    worker = SelfPlayWorker(
        move_selector,
        max_plies=settings.max_game_plies,
        mcts_simulations=settings.mcts_simulations_self_play,
        temperature=settings.temperature,
        temperature_cutoff=settings.temperature_move_cutoff,
    )

    num_games = args.games or settings.self_play_games_per_cycle
    buffer = ReplayBuffer(settings.replay_buffer_capacity)
    buffer_path = settings.replay_buffer_dir / "replay_buffer.npz"
    if buffer_path.exists():
        buffer = ReplayBuffer.load(buffer_path)

    for i in range(num_games):
        result = worker.play_game(random_seed=settings.random_seed + i)
        buffer.extend(result.experiences)
        SelfPlayWorker.save_game(result, settings.sample_games_dir)
        print(
            f"Game {i + 1}/{num_games}: {result.metadata.result} "
            f"({result.metadata.move_count} plies)"
        )

    buffer.save(buffer_path)
    print(f"Replay buffer size: {len(buffer)}")


if __name__ == "__main__":
    main()
