# Model Design

## Input Planes

20 planes × 8 × 8 board (float32):

| Planes 0–11 | Piece locations (white then black) |
| Plane 12 | Side to move (1.0 = white) |
| Planes 13–16 | Castling rights |
| Plane 17 | En passant square |
| Plane 18 | Halfmove clock / 100 |
| Plane 19 | Fullmove number / 500 |

## Residual Network

Default configuration:

- 64 channels
- 4 residual blocks
- Each block: Conv3×3 → BN → ReLU → Conv3×3 → BN → skip connection

## Policy Head

Conv 1×1 → BN → ReLU → Flatten → Linear → 20,480 logits

Legal-move masking is applied **outside** the network during inference and training target preparation.

## Value Head

Conv 1×1 → BN → ReLU → Flatten → Linear(256) → ReLU → Linear(1) → Tanh

Output range: [-1, 1] representing expected outcome for the player to move.

## Model Size Tradeoffs

| Larger Model | Smaller Model (default) |
|--------------|-------------------------|
| Better capacity | Faster CPU inference |
| Slower training | Suitable for local PoC |
| More memory | Easier to iterate |

## CPU Constraints

Default settings target typical laptops without GPU. Increase channels, residual blocks, and MCTS simulations for stronger play at higher compute cost.
