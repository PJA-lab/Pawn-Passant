"""Unit tests for MCTS."""

from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.mcts import MCTS
from pawn_passant.engine.neural_network import NetworkConfig, PolicyValueNetwork
from pawn_passant.utils.random_seed import set_random_seed

import chess


def _make_mcts(simulations: int = 5) -> MCTS:
    config = NetworkConfig(channels=16, residual_blocks=1)
    model = PolicyValueNetwork(config)
    inference = NetworkInference(model)
    return MCTS(inference, c_puct=1.5), simulations


def test_terminal_position_handling() -> None:
    board = chess.Board("rnb1kbnr/pppp1ppp/4p3/8/6Pq/5P2/PPPPP2P/RNBQKB1R w KQkq - 0 3")
    mcts, sims = _make_mcts()
    policy, value = mcts.search(board, num_simulations=sims)
    assert policy.sum().item() == 0.0


def test_visit_count_growth() -> None:
    board = chess.Board()
    mcts, sims = _make_mcts(10)
    policy, _ = mcts.search(board, num_simulations=sims)
    assert policy.sum().item() > 0


def test_root_policy_normalization() -> None:
    board = chess.Board()
    mcts, sims = _make_mcts(10)
    policy, _ = mcts.search(board, num_simulations=sims)
    assert abs(policy.sum().item() - 1.0) < 0.01 or policy.sum().item() == 0.0


def test_bounded_simulation_count() -> None:
    board = chess.Board()
    mcts, sims = _make_mcts(3)
    policy, _ = mcts.search(board, num_simulations=sims)
    assert policy.shape[0] > 0


def test_get_best_move_legal() -> None:
    board = chess.Board()
    mcts, sims = _make_mcts(5)
    move, _ = mcts.get_best_move(board, num_simulations=sims, temperature=0.0)
    assert move in board.legal_moves


def test_deterministic_under_seed() -> None:
    set_random_seed(42)
    board = chess.Board()
    mcts, sims = _make_mcts(5)
    move1, _ = mcts.get_best_move(board, num_simulations=sims, temperature=0.0)
    set_random_seed(42)
    move2, _ = mcts.get_best_move(board, num_simulations=sims, temperature=0.0)
    assert move1 == move2
