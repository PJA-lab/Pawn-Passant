"""Integration tests for self-play."""

from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.move_selector import MoveSelector
from pawn_passant.engine.neural_network import NetworkConfig, PolicyValueNetwork
from pawn_passant.training.self_play import SelfPlayWorker
from pawn_passant.utils.random_seed import set_random_seed


def test_complete_short_game() -> None:
    set_random_seed(42)
    config = NetworkConfig(channels=16, residual_blocks=1)
    model = PolicyValueNetwork(config)
    inference = NetworkInference(model)
    selector = MoveSelector(inference, c_puct=1.5)

    worker = SelfPlayWorker(selector, max_plies=20, mcts_simulations=5)
    result = worker.play_game()

    assert result.metadata.move_count > 0
    assert len(result.experiences) > 0
    assert result.pgn


def test_experience_outcome_labeling() -> None:
    set_random_seed(42)
    config = NetworkConfig(channels=16, residual_blocks=1)
    model = PolicyValueNetwork(config)
    selector = MoveSelector(NetworkInference(model), c_puct=1.5)
    worker = SelfPlayWorker(selector, max_plies=10, mcts_simulations=3)
    result = worker.play_game()

    for exp in result.experiences:
        assert -1.0 <= exp.value_target <= 1.0
        exp.validate()


def test_max_ply_draw() -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    model = PolicyValueNetwork(config)
    selector = MoveSelector(NetworkInference(model), c_puct=1.5)
    worker = SelfPlayWorker(selector, max_plies=4, mcts_simulations=2)
    result = worker.play_game()
    assert result.metadata.move_count <= 4
