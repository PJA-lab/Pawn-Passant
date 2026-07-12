# Pawn Passant

**A Self-Learning Chess AI**

Pawn Passant is a focused reinforcement-learning proof of concept. It is designed to demonstrate self-play, policy-and-value learning, Monte Carlo Tree Search, checkpoint evaluation, and measurable experimentation. It is not intended to match the playing strength or computational scale of engines such as Stockfish or AlphaZero.

## Overview

Pawn Passant trains a chess-playing neural network entirely through self-play. Starting from random weights, the system generates games, learns from them, evaluates new checkpoints against the current best, and promotes improvements iteratively.

## Why This Project Exists

This project demonstrates end-to-end reinforcement learning for chess without relying on human game databases. It showcases how a system can improve through its own experience—a core idea behind AlphaZero-style training, implemented at a scale suitable for local CPU experimentation.

## What Self-Learning Means

The AI never trains on grandmaster games or opening books. It learns only from:

1. Games it plays against itself
2. MCTS-derived policy targets
3. Final game outcomes as value labels

## How It Works

```mermaid
flowchart TB
    subgraph Input
        Board[Chess Board]
    end

    subgraph Encoding
        BE[Board Encoder]
        ME[Move Encoder]
    end

    subgraph Engine
        NN[Policy-Value Network]
        MCTS[MCTS Search]
    end

    subgraph Training
        SP[Self-Play]
        RB[Replay Buffer]
        TR[Trainer]
        EV[Evaluator]
        CP[Checkpoint Manager]
    end

    subgraph Gameplay
        HvAI[Human vs AI]
        API[FastAPI]
    end

    Board --> BE
    BE --> NN
    NN --> MCTS
    MCTS --> SP
    SP --> RB
    RB --> TR
    TR --> EV
    EV --> CP
    CP --> SP
    CP --> HvAI
    CP --> API
    ME --> MCTS
```

## Learning Loop

```mermaid
flowchart LR
    A[Load Best Model] --> B[Self-Play Games]
    B --> C[Store Experiences]
    C --> D[Train Candidate]
    D --> E[Evaluate vs Best]
    E --> F{Score Rate >= Threshold?}
    F -->|Yes| G[Promote Candidate]
    F -->|No| H[Reject Candidate]
    G --> A
    H --> A
```

## Architecture

| Package | Responsibility |
|---------|----------------|
| `chess/` | Board encoding, move encoding, legal-move masking |
| `engine/` | Neural network, MCTS, inference |
| `training/` | Self-play, replay buffer, training, evaluation |
| `gameplay/` | Human and AI terminal interfaces |
| `api/` | Lightweight FastAPI gameplay server |

## Board Representation

20 feature planes (8×8 each):

- 12 piece planes (6 per color)
- Side to move
- 4 castling rights planes
- En passant availability
- Halfmove clock (normalized)
- Move count (normalized)

Perspective: rank 0 = rank 1 (White's back rank), file 0 = file a.

## Move Representation

Fixed action space: **64 × 64 × 5 = 20,480** actions

- 64 source squares × 64 destination squares × 5 promotion states
- Promotion states: none, knight, bishop, rook, queen
- Castling encoded as normal king moves

## Policy-and-Value Network

Compact convolutional network:

- Input convolution + batch norm + ReLU
- 4 residual blocks (64 channels default)
- Policy head: logits over full action space
- Value head: scalar in [-1, 1] via tanh

## Monte Carlo Tree Search

```mermaid
flowchart TD
    S[Selection] --> E{Terminal?}
    E -->|No| X[Expansion]
    X --> N[Neural Evaluation]
    N --> B[Backup]
    E -->|Yes| B
    B --> S
```

PUCT selection: `score = Q + U` where U encourages exploration via policy priors.

## Self-Play

Each position stores:

- Encoded board state
- MCTS visit-count policy
- Final game outcome (from player-to-move perspective)

Exploration via temperature scheduling and Dirichlet noise at the root (self-play only).

## Training

Combined loss:

```
Total = Policy CE + Value MSE + L2 regularization
```

Policy targets are MCTS visit-count distributions, not single move labels.

## Candidate Evaluation

After training, the candidate plays head-to-head games against the best model:

```
score rate = (wins + 0.5 × draws) / total games
```

Promotion when `score rate >= PROMOTION_SCORE_THRESHOLD` (default 0.55).

## Model Promotion

```mermaid
flowchart TD
    A[Train Candidate] --> B[Save to candidates/]
    B --> C[Play Evaluation Games]
    C --> D[Calculate Score Rate]
    D --> E{>= Threshold?}
    E -->|Yes| F[Archive Old Best]
    F --> G[Copy Candidate to best/]
    E -->|No| H[Keep Current Best]
```

## Human Gameplay

```bash
python -m pawn_passant.gameplay.human_vs_ai --color white
```

Enter moves in UCI format (e.g., `e2e4`, `g1f3`, `e7e8q`).

## Technology Stack

- Python 3.12, PyTorch, python-chess
- FastAPI, Uvicorn, Pydantic 2.x
- NumPy, Matplotlib, SQLite/JSONL metrics
- Pytest, Ruff, MyPy, Docker

## Repository Structure

See the project root for `pawn_passant/`, `scripts/`, `tests/`, `docs/`, `models/`, and `data/`.

## Getting Started

### Prerequisites

- Python 3.12+
- pip

### Installation

```bash
git clone <repository-url> pawn-passant
cd pawn-passant
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
cp .env.example .env
```

Windows users without Make can run the equivalent commands directly (see Makefile targets).

## Configuration

Copy `.env.example` to `.env`. Key settings:

| Setting | Default | Description |
|---------|---------|-------------|
| `RANDOM_SEED` | 42 | Reproducibility seed |
| `MCTS_SIMULATIONS_SELF_PLAY` | 50 | MCTS sims during self-play |
| `SELF_PLAY_GAMES_PER_CYCLE` | 4 | Games per training cycle |
| `TRAINING_EPOCHS` | 1 | Epochs per cycle |
| `EVALUATION_GAMES` | 4 | Head-to-head eval games |
| `PROMOTION_SCORE_THRESHOLD` | 0.55 | Promotion threshold |

## Initialize the First Model

```bash
python -m scripts.initialize_model
# or: make initialize
```

## Run Self-Play

```bash
python -m scripts.run_self_play
# or: make self-play
```

## Train a Candidate

```bash
python -m scripts.train_model
# or: make train
```

## Evaluate Models

```bash
python -m scripts.evaluate_models
# or: make evaluate
```

## Run a Complete Training Cycle

```bash
python -m scripts.run_training_cycle
# or: make training-cycle
```

## Play Against the AI

```bash
python -m pawn_passant.gameplay.human_vs_ai --color white --simulations 50
# or: make play
```

## Run the API

```bash
uvicorn pawn_passant.api.main:app --host 0.0.0.0 --port 8000
# or: make api
```

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/games -H "Content-Type: application/json" \
  -d '{"human_color": "white", "checkpoint": "best", "mcts_simulations": 50}'
```

## Generate Charts

```bash
python -m scripts.generate_charts
# or: make charts
```

Charts are saved to `data/metrics/charts/` after training cycles record metrics.

## Testing

```bash
pytest
ruff check .
ruff format --check .
mypy pawn_passant scripts
python -m scripts.smoke_test
```

## Example Results

After running training cycles, metrics are stored in `data/metrics/metrics.jsonl`. Charts can be generated with the chart script. Placeholder paths:

- `data/metrics/charts/total_loss.png`
- `data/metrics/charts/score_rate.png`
- `data/metrics/charts/promotions.png`

No fabricated performance claims are included. Meaningful improvement requires many cycles with larger settings.

## Project Scope

**In scope:** Self-play RL, MCTS, checkpoint evaluation, human/API gameplay, local metrics.

**Out of scope:** Stockfish integration, distributed training, online multiplayer, human game training.

## Known Limitations

- Low MCTS simulation counts limit playing strength
- Small evaluation sets produce noisy promotion decisions
- CPU-only defaults are slow for serious training
- Exact reproducibility may vary across PyTorch versions and hardware
- In-memory API games are lost on restart

## Design Tradeoffs

- Compact network for CPU experimentation vs. stronger play
- 20,480 action space for clarity vs. efficiency
- Local JSONL metrics vs. cloud experiment tracking
- Head-to-head promotion vs. loss-only selection

## Skills Demonstrated

- Chess state representation and move encoding
- Convolutional policy-value networks
- Monte Carlo Tree Search with PUCT
- Self-play data generation
- Replay buffer management
- Reinforcement learning training loops
- Model checkpointing and promotion
- FastAPI backend development
- Automated testing and Docker deployment

## License

MIT License — see [LICENSE](LICENSE).
