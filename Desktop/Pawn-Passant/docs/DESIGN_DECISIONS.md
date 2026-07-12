# Design Decisions

## Why python-chess?

Mature, well-tested chess rules engine. Handles legality, castling, en passant, repetition, and PGN export without reinventing chess logic.

## Why No Human Game Data?

The project demonstrates pure self-play reinforcement learning—the AI improves only from its own games, matching the AlphaZero training philosophy at PoC scale.

## Why a Compact Network?

64 channels and 4 residual blocks balance architectural demonstration with CPU-feasible iteration. Larger networks require GPU time for meaningful training.

## Why Low MCTS Simulation Counts?

Default 25–100 simulations complete quickly on CPU. Production AlphaZero systems use thousands of simulations per move.

## Why a Local Replay Buffer?

Simple NPZ persistence avoids database complexity. Sufficient for bounded PoC training without distributed infrastructure.

## Why Head-to-Head Promotion?

Training loss can decrease while playing strength stagnates or regresses. Direct evaluation against the incumbent best model is a conservative, interpretable promotion criterion.

## Why Internal Rating Estimates Are Not Official Elo

The optional internal Elo estimate is derived from small candidate-vs-best samples. It is labeled explicitly as an internal checkpoint rating estimate, not FIDE or online platform ratings.

## Why Terminal Gameplay Is Sufficient for MVP

A terminal interface and lightweight API demonstrate human-AI interaction without frontend complexity. The focus is the learning pipeline, not a chess platform UI.
