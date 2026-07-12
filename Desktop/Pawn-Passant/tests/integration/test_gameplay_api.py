"""Integration tests for gameplay API."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pawn_passant.api.main import app
from pawn_passant.engine.neural_network import NetworkConfig
from pawn_passant.training.checkpoint_manager import CheckpointManager

GAME_PAYLOAD = {
    "human_color": "white",
    "checkpoint": "best",
    "mcts_simulations": 2,
}


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    model_dir = tmp_path / "models"
    manager = CheckpointManager(model_dir, NetworkConfig(channels=16, residual_blocks=1))
    manager.initialize_model(random_seed=42)

    import pawn_passant.api.dependencies as deps

    original = deps.get_checkpoint_manager

    def patched() -> CheckpointManager:
        return CheckpointManager(model_dir, NetworkConfig(channels=16, residual_blocks=1))

    deps.get_checkpoint_manager = patched
    yield TestClient(app)
    deps.get_checkpoint_manager = original


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_create_game(client: TestClient) -> None:
    response = client.post("/games", json=GAME_PAYLOAD)
    assert response.status_code == 201
    data = response.json()
    assert "game_id" in data
    assert data["status"] == "ongoing"


def test_submit_legal_move(client: TestClient) -> None:
    create = client.post("/games", json=GAME_PAYLOAD)
    game_id = create.json()["game_id"]
    response = client.post(f"/games/{game_id}/moves", json={"move": "e2e4"})
    assert response.status_code == 200
    assert response.json()["human_move"] == "e2e4"


def test_reject_illegal_move(client: TestClient) -> None:
    create = client.post("/games", json=GAME_PAYLOAD)
    game_id = create.json()["game_id"]
    response = client.post(f"/games/{game_id}/moves", json={"move": "e2e5"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "ILLEGAL_MOVE"


def test_get_game(client: TestClient) -> None:
    create = client.post("/games", json=GAME_PAYLOAD)
    game_id = create.json()["game_id"]
    response = client.get(f"/games/{game_id}")
    assert response.status_code == 200


def test_resign(client: TestClient) -> None:
    create = client.post("/games", json=GAME_PAYLOAD)
    game_id = create.json()["game_id"]
    response = client.post(f"/games/{game_id}/resign")
    assert response.status_code == 200
    assert response.json()["status"] == "resigned"


def test_delete_game(client: TestClient) -> None:
    create = client.post("/games", json=GAME_PAYLOAD)
    game_id = create.json()["game_id"]
    response = client.delete(f"/games/{game_id}")
    assert response.status_code == 204


def test_unknown_game(client: TestClient) -> None:
    response = client.get("/games/nonexistent")
    assert response.status_code == 400
