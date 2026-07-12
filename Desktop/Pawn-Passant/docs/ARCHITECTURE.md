# Architecture

## Package Responsibilities

### `pawn_passant.chess`

Encodes chess positions and moves into fixed-size tensors and action indices. Provides legal-move masking shared across inference, MCTS, training, and gameplay.

### `pawn_passant.engine`

Contains the policy-value neural network, inference wrapper, MCTS implementation, and move selection logic.

### `pawn_passant.training`

Orchestrates the learning loop: self-play, replay buffer, training, evaluation, checkpoint management, and metrics.

### `pawn_passant.gameplay`

Terminal interfaces for human-vs-AI and AI-vs-AI demonstration.

### `pawn_passant.api`

Thin FastAPI layer over in-memory game sessions.

### `pawn_passant.config` / `pawn_passant.utils`

Pydantic settings, logging, device selection, and random seeding.

## Data Flow

1. **Self-play:** Best model + MCTS → game trajectories → `TrainingExperience` records
2. **Replay buffer:** Experiences stored in bounded FIFO buffer (NPZ format)
3. **Training:** Sample batches → policy + value loss → candidate checkpoint
4. **Evaluation:** Candidate vs best head-to-head games → score rate → promote/reject
5. **Gameplay:** Load checkpoint → MCTS move selection → human/API interaction

## Model Inference

`NetworkInference` encodes boards, runs batch or single forward passes, and applies legal-move masking outside the network.

## Self-Play

`SelfPlayWorker` plays complete games, storing MCTS visit-count policies and labeling positions with final outcomes from the perspective of the player to move.

## Replay Buffer

Bounded deque with random sampling. Persisted as compressed NPZ with JSON metadata sidecar.

## Training

`Trainer` computes cross-entropy policy loss and MSE value loss with AdamW, gradient clipping, and weight decay.

## Evaluation

`ModelEvaluator` alternates candidate colors, disables exploration noise, and computes promotion score rate.

## Gameplay API

In-memory `GameStore` holds active sessions. Games are ephemeral (lost on process restart).
