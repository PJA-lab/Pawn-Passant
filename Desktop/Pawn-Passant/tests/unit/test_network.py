"""Unit tests for neural network."""

import torch
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE
from pawn_passant.engine.neural_network import NetworkConfig, PolicyValueNetwork


def test_single_position_output_shape() -> None:
    config = NetworkConfig(channels=32, residual_blocks=2)
    model = PolicyValueNetwork(config)
    x = torch.randn(20, 8, 8)
    policy, value = model(x)
    assert policy.shape == (1, ACTION_SPACE_SIZE)
    assert value.shape == (1, 1)


def test_batch_output_shape() -> None:
    config = NetworkConfig(channels=32, residual_blocks=2)
    model = PolicyValueNetwork(config)
    x = torch.randn(4, 20, 8, 8)
    policy, value = model(x)
    assert policy.shape == (4, ACTION_SPACE_SIZE)
    assert value.shape == (4, 1)


def test_value_output_range() -> None:
    config = NetworkConfig(channels=32, residual_blocks=2)
    model = PolicyValueNetwork(config)
    x = torch.randn(8, 20, 8, 8)
    _, value = model(x)
    assert value.min().item() >= -1.0
    assert value.max().item() <= 1.0


def test_save_and_load() -> None:
    config = NetworkConfig(channels=32, residual_blocks=2)
    model = PolicyValueNetwork(config)
    state = model.state_dict()
    model2 = PolicyValueNetwork(config)
    model2.load_state_dict(state)
    x = torch.randn(1, 20, 8, 8)
    p1, v1 = model(x)
    p2, v2 = model2(x)
    assert torch.allclose(p1, p2)
    assert torch.allclose(v1, v2)


def test_cpu_inference() -> None:
    config = NetworkConfig(channels=16, residual_blocks=1)
    model = PolicyValueNetwork(config)
    model.eval()
    with torch.no_grad():
        policy, value = model(torch.randn(1, 20, 8, 8))
    assert policy.device.type == "cpu"
