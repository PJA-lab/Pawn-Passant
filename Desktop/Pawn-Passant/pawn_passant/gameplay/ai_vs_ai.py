"""AI versus AI demo gameplay."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import chess.pgn

import chess
from pawn_passant.config.logging import configure_logging, get_logger
from pawn_passant.config.settings import get_settings
from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.move_selector import MoveSelector
from pawn_passant.gameplay.board_display import print_board
from pawn_passant.gameplay.human_vs_ai import load_model_from_checkpoint
from pawn_passant.utils.random_seed import set_random_seed

logger = get_logger(__name__)


class AIVsAI:
    """Watch two AI models play against each other."""

    def __init__(
        self,
        white_selector: MoveSelector,
        black_selector: MoveSelector,
        mcts_simulations: int = 50,
        max_plies: int = 160,
        output_dir: Path | None = None,
        display_moves: bool = True,
    ) -> None:
        self.white_selector = white_selector
        self.black_selector = black_selector
        self.mcts_simulations = mcts_simulations
        self.max_plies = max_plies
        self.output_dir = output_dir or get_settings().sample_games_dir
        self.display_moves = display_moves

    def play(
        self,
        white_name: str = "White AI",
        black_name: str = "Black AI",
    ) -> chess.Board:
        """Play a complete AI vs AI game."""
        board = chess.Board()
        move_number = 1
        ply_count = 0

        print(f"\n=== {white_name} vs {black_name} ===\n")

        while not board.is_game_over(claim_draw=True) and ply_count < self.max_plies:
            if self.display_moves:
                print_board(board)
                print(f"Move {move_number} ({'White' if board.turn == chess.WHITE else 'Black'})")

            selector = self.white_selector if board.turn == chess.WHITE else self.black_selector
            move, _ = selector.select_move(
                board,
                num_simulations=self.mcts_simulations,
                temperature=0.0,
                add_root_noise=False,
                move_number=move_number,
            )

            player = "White" if board.turn == chess.WHITE else "Black"
            print(f"{player}: {move.uci()}\n")

            board.push(move)
            ply_count += 1
            if board.turn == chess.WHITE:
                move_number += 1

        if self.display_moves:
            print_board(board)

        if ply_count >= self.max_plies and not board.is_game_over(claim_draw=True):
            print(f"Game ended by max plies ({self.max_plies}). Draw.")
        else:
            print(f"Result: {board.result(claim_draw=True)}")

        self._save_pgn(board, white_name, black_name)
        return board

    def _save_pgn(self, board: chess.Board, white_name: str, black_name: str) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        game = chess.pgn.Game()
        game.headers["Event"] = "Pawn Passant AI vs AI"
        game.headers["White"] = white_name
        game.headers["Black"] = black_name
        game.headers["Result"] = (
            board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
        )

        node = game
        for move in board.move_stack:
            node = node.add_variation(move)  # type: ignore[assignment]

        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"ai_vs_ai_{timestamp}.pgn"
        with path.open("w", encoding="utf-8") as file:
            exporter = chess.pgn.FileExporter(file)
            game.accept(exporter)
        print(f"Game saved to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI vs AI demo")
    parser.add_argument("--white", default="best", help="White checkpoint")
    parser.add_argument("--black", default="best", help="Black checkpoint")
    parser.add_argument("--simulations", type=int, default=None)
    parser.add_argument("--quiet", action="store_true", help="Hide board display")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings)
    set_random_seed(settings.random_seed)

    white_model = load_model_from_checkpoint(args.white)
    black_model = load_model_from_checkpoint(args.black)

    white_inference = NetworkInference(white_model)
    black_inference = NetworkInference(black_model)

    white_selector = MoveSelector(white_inference, c_puct=settings.mcts_c_puct)
    black_selector = MoveSelector(black_inference, c_puct=settings.mcts_c_puct)

    simulations = args.simulations or settings.mcts_simulations_evaluation

    game = AIVsAI(
        white_selector,
        black_selector,
        mcts_simulations=simulations,
        max_plies=settings.max_game_plies,
        display_moves=not args.quiet,
    )
    game.play(white_name=args.white, black_name=args.black)


if __name__ == "__main__":
    main()
