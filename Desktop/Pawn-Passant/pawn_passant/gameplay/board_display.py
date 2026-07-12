"""Terminal board display utilities."""

import chess


def display_board(board: chess.Board) -> str:
    """Return ASCII representation of the board."""
    lines: list[str] = []
    lines.append("  +-----------------+")
    for rank in range(7, -1, -1):
        row = f"{rank + 1} |"
        for file in range(8):
            square = chess.square(file, rank)
            piece = board.piece_at(square)
            symbol = "." if piece is None else piece.symbol()
            row += f" {symbol}"
        row += " |"
        lines.append(row)
    lines.append("  +-----------------+")
    lines.append("    a b c d e f g h")
    return "\n".join(lines)


def print_board(board: chess.Board) -> None:
    """Print board to stdout."""
    print(display_board(board))
