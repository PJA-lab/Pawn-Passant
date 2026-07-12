"""Complete training cycle orchestration."""

from __future__ import annotations

import copy
import time

from pawn_passant.config.logging import get_logger
from pawn_passant.config.settings import Settings, get_settings
from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.move_selector import MoveSelector
from pawn_passant.engine.neural_network import NetworkConfig
from pawn_passant.training.checkpoint_manager import CheckpointManager
from pawn_passant.training.evaluator import create_evaluator_from_models
from pawn_passant.training.metrics import CycleMetrics, MetricsTracker
from pawn_passant.training.replay_buffer import ReplayBuffer
from pawn_passant.training.self_play import SelfPlayWorker
from pawn_passant.training.trainer import Trainer
from pawn_passant.utils.random_seed import set_random_seed

logger = get_logger(__name__)


class TrainingPipeline:
    """Orchestrate self-play, training, evaluation, and promotion."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.network_config = NetworkConfig(
            channels=self.settings.model_channels,
            residual_blocks=self.settings.residual_blocks,
        )
        self.checkpoint_manager = CheckpointManager(
            self.settings.model_directory,
            self.network_config,
        )
        self.metrics_tracker = MetricsTracker(self.settings.metrics_dir)
        self.replay_buffer = ReplayBuffer(self.settings.replay_buffer_capacity)

        buffer_path = self.settings.replay_buffer_dir / "replay_buffer.npz"
        if buffer_path.exists():
            self.replay_buffer = ReplayBuffer.load(buffer_path)

    def run_cycle(self, iteration: int = 1) -> CycleMetrics:
        """Run one complete training cycle."""
        set_random_seed(self.settings.random_seed + iteration)
        logger.info("Starting training cycle %d", iteration)

        cycle_metrics = CycleMetrics(iteration=iteration)
        start_total = time.time()

        # Load best model
        if not self.checkpoint_manager.best_exists():
            logger.info("No best model found, initializing random model")
            best_model = self.checkpoint_manager.initialize_model(
                random_seed=self.settings.random_seed,
            )
            best_metadata = None
        else:
            best_model, best_metadata, _ = self.checkpoint_manager.load_best()
            cycle_metrics.best_checkpoint_id = (
                best_metadata.checkpoint_id if best_metadata else "best"
            )

        # Self-play
        sp_start = time.time()
        inference = NetworkInference(best_model)
        move_selector = MoveSelector(
            inference,
            c_puct=self.settings.mcts_c_puct,
            dirichlet_alpha=self.settings.dirichlet_alpha,
            dirichlet_epsilon=self.settings.dirichlet_epsilon,
        )
        worker = SelfPlayWorker(
            move_selector,
            max_plies=self.settings.max_game_plies,
            mcts_simulations=self.settings.mcts_simulations_self_play,
            temperature=self.settings.temperature,
            temperature_cutoff=self.settings.temperature_move_cutoff,
        )

        termination_counts: dict[str, int] = {}
        total_plies = 0
        checkmate_count = 0

        for _ in range(self.settings.self_play_games_per_cycle):
            result = worker.play_game(
                checkpoint_name="best",
                random_seed=self.settings.random_seed,
            )
            self.replay_buffer.extend(result.experiences)
            SelfPlayWorker.save_game(result, self.settings.sample_games_dir)

            total_plies += result.metadata.move_count
            term = result.metadata.termination
            termination_counts[term] = termination_counts.get(term, 0) + 1
            if term == "checkmate":
                checkmate_count += 1

            if result.metadata.result == "1-0":
                cycle_metrics.white_wins += 1
            elif result.metadata.result == "0-1":
                cycle_metrics.black_wins += 1
            else:
                cycle_metrics.draws += 1

        cycle_metrics.self_play_games_completed = self.settings.self_play_games_per_cycle
        cycle_metrics.average_game_length = (
            total_plies / self.settings.self_play_games_per_cycle
            if self.settings.self_play_games_per_cycle > 0
            else 0.0
        )
        cycle_metrics.checkmate_count = checkmate_count
        cycle_metrics.termination_counts = termination_counts
        cycle_metrics.replay_buffer_size = len(self.replay_buffer)
        cycle_metrics.self_play_duration = time.time() - sp_start

        buffer_path = self.settings.replay_buffer_dir / "replay_buffer.npz"
        self.replay_buffer.save(buffer_path)

        # Train candidate
        train_start = time.time()
        candidate_model = copy.deepcopy(best_model)
        trainer = Trainer(
            candidate_model,
            learning_rate=self.settings.learning_rate,
            weight_decay=self.settings.weight_decay,
            gradient_clip_norm=self.settings.gradient_clip_norm,
        )

        epoch_metrics_list = trainer.train_epochs(
            self.replay_buffer,
            batch_size=self.settings.training_batch_size,
            epochs=self.settings.training_epochs,
        )

        last_metrics = epoch_metrics_list[-1] if epoch_metrics_list else None
        if last_metrics:
            cycle_metrics.total_loss = last_metrics.total_loss
            cycle_metrics.policy_loss = last_metrics.policy_loss
            cycle_metrics.value_loss = last_metrics.value_loss
        cycle_metrics.training_duration = time.time() - train_start

        candidate_path = self.checkpoint_manager.save_candidate(
            candidate_model,
            training_iteration=iteration,
            random_seed=self.settings.random_seed,
            metrics_summary={"total_loss": cycle_metrics.total_loss},
            optimizer=trainer.optimizer,
        )
        cycle_metrics.candidate_checkpoint_id = candidate_path.stem

        # Evaluate
        eval_start = time.time()
        evaluator = create_evaluator_from_models(
            candidate_model,
            best_model,
            c_puct=self.settings.mcts_c_puct,
            max_plies=self.settings.max_game_plies,
        )
        eval_result = evaluator.evaluate(
            num_games=self.settings.evaluation_games,
            mcts_simulations=self.settings.mcts_simulations_evaluation,
            promotion_threshold=self.settings.promotion_score_threshold,
        )
        evaluator.save_evaluation(eval_result, self.settings.sample_games_dir)

        cycle_metrics.evaluation_wins = eval_result.candidate_wins
        cycle_metrics.evaluation_losses = eval_result.candidate_losses
        cycle_metrics.evaluation_draws = eval_result.draws
        cycle_metrics.candidate_score_rate = eval_result.score_rate
        cycle_metrics.candidate_promoted = eval_result.promoted
        cycle_metrics.internal_elo_estimate = eval_result.internal_elo_estimate
        cycle_metrics.evaluation_duration = time.time() - eval_start

        if eval_result.promoted:
            self.checkpoint_manager.promote_candidate(candidate_path)
            logger.info("Candidate promoted with score rate %.3f", eval_result.score_rate)
        else:
            logger.info(
                "Candidate rejected with score rate %.3f (threshold %.3f)",
                eval_result.score_rate,
                self.settings.promotion_score_threshold,
            )

        self.metrics_tracker.record(cycle_metrics)

        total_duration = time.time() - start_total
        logger.info("Training cycle %d completed in %.1fs", iteration, total_duration)

        return cycle_metrics

    def print_summary(self, metrics: CycleMetrics) -> None:
        """Print concise cycle summary."""
        print("\n=== Training Cycle Summary ===")
        print(f"Iteration:              {metrics.iteration}")
        print(f"Self-play games:        {metrics.self_play_games_completed}")
        print(f"Replay buffer size:     {metrics.replay_buffer_size}")
        print(f"Total loss:             {metrics.total_loss:.4f}")
        print(f"Evaluation score rate:  {metrics.candidate_score_rate:.3f}")
        print(f"Candidate promoted:     {metrics.candidate_promoted}")
        if metrics.internal_elo_estimate is not None:
            print(f"Internal Elo estimate:  {metrics.internal_elo_estimate:.1f}")
        print("==============================\n")
