# Demo Guide

Exact commands for demonstrating Pawn Passant locally.

## 1. Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip install -e .
copy .env.example .env        # Windows
```

## 2. Model Initialization

```bash
python -m scripts.initialize_model
```

## 3. Smoke Test

```bash
python -m scripts.smoke_test
```

## 4. Self-Play

```bash
python -m scripts.run_self_play --games 2
```

## 5. Training

```bash
python -m scripts.train_model
```

## 6. Evaluation

```bash
python -m scripts.evaluate_models
```

## 7. Full Training Cycle

```bash
python -m scripts.run_training_cycle --iteration 1
```

## 8. Human Play

```bash
python -m pawn_passant.gameplay.human_vs_ai --color white --simulations 25
```

Example moves: `e2e4`, `g1f3`, `quit`

## 9. AI vs AI

```bash
python -m pawn_passant.gameplay.ai_vs_ai --white best --black best --simulations 25
```

## 10. API

Start server:

```bash
uvicorn pawn_passant.api.main:app --host 0.0.0.0 --port 8000
```

Create game:

```bash
curl -X POST http://localhost:8000/games ^
  -H "Content-Type: application/json" ^
  -d "{\"human_color\": \"white\", \"checkpoint\": \"best\", \"mcts_simulations\": 25}"
```

Submit move (replace `{game_id}`):

```bash
curl -X POST http://localhost:8000/games/{game_id}/moves ^
  -H "Content-Type: application/json" ^
  -d "{\"move\": \"e2e4\"}"
```

Get game state:

```bash
curl http://localhost:8000/games/{game_id}
```

Resign:

```bash
curl -X POST http://localhost:8000/games/{game_id}/resign
```

Delete game:

```bash
curl -X DELETE http://localhost:8000/games/{game_id}
```

## 11. Chart Generation

```bash
python -m scripts.generate_charts
```

Requires at least one completed training cycle with recorded metrics.

## Docker

```bash
docker compose up --build
```

API available at http://localhost:8000/health
