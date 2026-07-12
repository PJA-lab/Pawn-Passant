"""Quick end-to-end smoke test with minimal settings."""

import tempfile
from pathlib import Path

from pawn_passant.chess.board_encoder import encode_board
from pawn_passant.chess.legal_moves import create_legal_move_mask, policy_from_logits
from pawn_passant.chess.move_encoder import encode_move
from pawn_passant.config.logging import configure_logging, get_logger
from pawn_passant.config.settings import Settings
from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.mcts import MCTS
from pawn_passant.engine.move_selector import MoveSelector
from pawn_passant.engine.neural_network import NetworkConfig, PolicyValueNetwork
from pawn_passant.training.checkpoint_manager import CheckpointManager
from pawn_passant.training.metrics import CycleMetrics, MetricsTracker
from pawn_passant.training.replay_buffer import ReplayBuffer
from pawn_passant.training.self_play import SelfPlayWorker
from pawn_passant.training.trainer import Trainer
from pawn_passant.utils.random_seed import set_random_seed

import chess

logger = get_logger(__name__)


def run_smoke_test() -> None:
    """Run abbreviated end-to-end validation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        settings = Settings.model_validate(
            {
                "model_directory": str(tmp / "models"),
                "data_directory": str(tmp / "data"),
                "mcts_simulations_self_play": 5,
                "max_game_plies": 20,
                "replay_buffer_capacity": 100,
                "training_batch_size": 4,
                "training_epochs": 1,
                "self_play_games_per_cycle": 1,
            }
        )

        configure_logging(settings)
        set_random_seed(settings.random_seed)

        print("1. Configuration loads... OK")

        board = chess.Board()
        encoded = encode_board(board)
        assert encoded.shape == (20, 8, 8)
        print("2. Board encoding works... OK")

        move = chess.Move.from_uci("e2e4")
        idx = encode_move(move)
        assert idx >= 0
        print("3. Move encoding works... OK")

        config = NetworkConfig(channels=32, residual_blocks=2)
        model = PolicyValueNetwork(config)
        print("4. Model initializes... OK")

        inference = NetworkInference(model)
        logits, policy, value = inference.evaluate_position(board)
        assert logits.shape[0] == config.action_space_size
        assert -1.0 <= value.item() <= 1.0
        print("5. Model performs inference... OK")

        mask = create_legal_move_mask(board)
        probs = policy_from_logits(logits, mask)
        assert abs(probs[mask].sum().item() - 1.0) < 0.01
        print("6. Legal-move masking works... OK")

        mcts = MCTS(inference, c_puct=1.5)
        visit_policy, _ = mcts.search(board, num_simulations=5)
        assert visit_policy.sum().item() > 0
        print("7. MCTS search completes... OK")

        move_selector = MoveSelector(inference, c_puct=1.5)
        worker = SelfPlayWorker(
            move_selector,
            max_plies=10,
            mcts_simulations=5,
        )
        result = worker.play_game()
        assert len(result.experiences) > 0
        print("8. Self-play game completes... OK")

        buffer = ReplayBuffer(100)
        buffer.extend(result.experiences)
        trainer = Trainer(model)
        metrics = trainer.train_epoch(buffer, batch_size=min(4, len(buffer)))
        assert metrics.total_loss >= 0
        print("9. Training batch completes... OK")

        manager = CheckpointManager(tmp / "models", config)
        path = manager.save_best(model, training_iteration=0, random_seed=42)
        loaded, meta, _ = manager.load_checkpoint(path)
        assert meta.training_iteration == 0
        print("10. Checkpoint save/load works... OK")

        tracker = MetricsTracker(tmp / "data" / "metrics")
        tracker.record(CycleMetrics(iteration=1, total_loss=metrics.total_loss))
        assert len(tracker.load_all()) == 1
        print("11. Metrics write successfully... OK")

    print("\n=== All smoke tests passed ===")


def main() -> None:
    run_smoke_test()


if __name__ == "__main__":
    main()
