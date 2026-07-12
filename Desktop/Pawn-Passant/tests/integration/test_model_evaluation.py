"""Integration tests for model evaluation."""

import copy

from pawn_passant.engine.neural_network import NetworkConfig, PolicyValueNetwork
from pawn_passant.training.evaluator import create_evaluator_from_models


def test_evaluation_runs() -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    best = PolicyValueNetwork(config)
    candidate = copy.deepcopy(best)

    evaluator = create_evaluator_from_models(
        candidate,
        best,
        max_plies=10,
    )
    result = evaluator.evaluate(
        num_games=2,
        mcts_simulations=3,
        promotion_threshold=0.55,
    )

    assert result.candidate_wins + result.candidate_losses + result.draws == 2
    assert 0.0 <= result.score_rate <= 1.0


def test_score_rate_calculation() -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    best = PolicyValueNetwork(config)
    candidate = copy.deepcopy(best)
    evaluator = create_evaluator_from_models(candidate, best, max_plies=6)

    result = evaluator.evaluate(num_games=2, mcts_simulations=2, promotion_threshold=0.55)
    expected = (result.candidate_wins + 0.5 * result.draws) / 2
    assert abs(result.score_rate - expected) < 0.001


def test_promotion_threshold() -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    best = PolicyValueNetwork(config)
    candidate = copy.deepcopy(best)
    evaluator = create_evaluator_from_models(candidate, best, max_plies=6)

    result = evaluator.evaluate(num_games=2, mcts_simulations=2, promotion_threshold=1.1)
    assert result.promoted is False

    result2 = evaluator.evaluate(num_games=2, mcts_simulations=2, promotion_threshold=0.0)
    assert result2.promoted is True
