# Learning Process

## Reinforcement Learning

Pawn Passant uses policy iteration via self-play:

- **Policy target:** MCTS visit-count distribution (improved policy)
- **Value target:** Final game outcome from current player's perspective

## Self-Play

The best model plays against itself. Each move uses MCTS guided by the network's policy and value estimates. Positions and policies are recorded; outcomes are assigned after the game ends.

## Policy Targets

MCTS visit counts form a probability distribution over legal moves. This is a softer target than the final move played, encoding the search's evaluation of alternatives.

## Value Targets

After the game ends:

| Outcome | Value |
|---------|-------|
| Win | +1 |
| Draw | 0 |
| Loss | -1 |

Values are from the perspective of the player who was to move in each stored state.

## Exploration

Self-play requires exploration to avoid deterministic loops:

- **Temperature:** Higher early (sample from visit counts), lower later (argmax)
- **Dirichlet noise:** Added to root priors during self-play only

Evaluation and human play disable noise and use low/zero temperature.

## Why Final Results Label Earlier Positions

This is Monte Carlo outcome evaluation: every position in a winning game for White receives +1 from White's perspective when White was to move. The network learns to predict eventual outcomes—a bootstrap toward temporal difference learning at scale.

## Why Evaluation Is Separate from Loss

Decreasing training loss does not guarantee improved chess ability. Head-to-head evaluation against the current best provides a direct measure of relative playing strength for promotion decisions.
