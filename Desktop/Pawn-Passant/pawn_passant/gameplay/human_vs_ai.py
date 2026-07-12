"""Human versus AI terminal gameplay."""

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
from pawn_passant.engine.neural_network import PolicyValueNetwork
from pawn_passant.exceptions import CheckpointNotFoundError, IllegalMoveError
from pawn_passant.gameplay.board_display import print_board
from pawn_passant.training.checkpoint_manager import CheckpointManager
from pawn_passant.utils.random_seed import set_random_seed

logger = get_logger(__name__)


class HumanVsAI:
    """Interactive human versus AI chess game."""

    def __init__(
        self,
        move_selector: MoveSelector,
        human_color: chess.Color = chess.WHITE,
        mcts_simulations: int = 50,
        output_dir: Path | None = None,
    ) -> None:
        self.move_selector = move_selector
        self.human_color = human_color
        self.mcts_simulations = mcts_simulations
        self.output_dir = output_dir or get_settings().sample_games_dir
        self.board = chess.Board()
        self.move_number = 1

    def play(self) -> None:
        """Run interactive game loop."""
        color_name = "White" if self.human_color == chess.WHITE else "Black"
        print("\n=== Pawn Passant: Human vs AI ===")
        print(f"You are playing as {color_name}. Enter moves in UCI format (e.g. e2e4).")
        print("Type 'quit' to resign, 'help' for commands.\n")

        while not self.board.is_game_over(claim_draw=True):
            print_board(self.board)
            print(f"FEN: {self.board.fen()}")

            if self.board.turn == self.human_color:
                self._human_move()
            else:
                self._ai_move()

            if self.board.turn == chess.WHITE:
                self.move_number += 1

        print_board(self.board)
        self._print_game_over()
        self._save_pgn()

    def _human_move(self) -> None:
        while True:
            try:
                user_input = input("\nYour move: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nGame aborted.")
                raise SystemExit(0) from None

            if user_input == "quit":
                print("You resigned.")
                self.board.clear_stack()
                return
            if user_input == "help":
                print("Enter moves in UCI format: e2e4, g1f3, e7e8q")
                print("Type 'quit' to resign.")
                continue

            try:
                move = chess.Move.from_uci(user_input)
                if move not in self.board.legal_moves:
                    raise IllegalMoveError(f"The move {user_input} is not legal.")
                self.board.push(move)
                return
            except ValueError:
                print(f"Invalid UCI format: {user_input}")
            except IllegalMoveError as exc:
                print(str(exc))

    def _ai_move(self) -> None:
        print("\nAI is thinking...")
        move, _ = self.move_selector.select_move(
            self.board,
            num_simulations=self.mcts_simulations,
            temperature=0.0,
            add_root_noise=False,
            move_number=self.move_number,
        )
        print(f"AI plays: {move.uci()}")
        self.board.push(move)

    def _print_game_over(self) -> None:
        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            print(f"\nCheckmate! {winner} wins.")
        elif self.board.is_stalemate():
            print("\nStalemate! Draw.")
        elif self.board.is_insufficient_material():
            print("\nDraw by insufficient material.")
        elif self.board.is_seventyfive_moves():
            print("\nDraw by seventy-five move rule.")
        elif self.board.is_fivefold_repetition():
            print("\nDraw by fivefold repetition.")
        else:
            print("\nGame over.")
        print(f"Result: {self.board.result(claim_draw=True)}")

    def _save_pgn(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        game = chess.pgn.Game()
        game.headers["Event"] = "Pawn Passant Human vs AI"
        game.headers["Date"] = datetime.now(UTC).strftime("%Y.%m.%d")
        human = "White" if self.human_color == chess.WHITE else "Black"
        game.headers["White"] = human if human == "White" else "Pawn Passant AI"
        game.headers["Black"] = human if human == "Black" else "Pawn Passant AI"
        game.headers["Result"] = self.board.result(claim_draw=True)

        node = game
        replay = chess.Board()
        for move in self.board.move_stack:
            node = node.add_variation(move)  # type: ignore[assignment]
            replay.push(move)

        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"human_vs_ai_{timestamp}.pgn"
        with path.open("w", encoding="utf-8") as file:
            exporter = chess.pgn.FileExporter(file)
            game.accept(exporter)
        print(f"Game saved to {path}")


def load_model_from_checkpoint(checkpoint: str) -> PolicyValueNetwork:
    """Load model from checkpoint name or path."""
    settings = get_settings()
    checkpoint_manager = CheckpointManager(
        settings.model_directory,
    )

    if checkpoint == "best":
        if not checkpoint_manager.best_exists():
            raise CheckpointNotFoundError("Best model not found. Run initialize_model first.")
        model, _, _ = checkpoint_manager.load_best()
        return model

    path = Path(checkpoint)
    if not path.exists():
        path = settings.model_directory / checkpoint
    model, _, _ = checkpoint_manager.load_checkpoint(path)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Play against Pawn Passant AI")
    parser.add_argument("--color", choices=["white", "black"], default="white")
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--simulations", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings)
    set_random_seed(settings.random_seed)

    model = load_model_from_checkpoint(args.checkpoint)
    inference = NetworkInference(model)
    move_selector = MoveSelector(inference, c_puct=settings.mcts_c_puct)

    human_color = chess.WHITE if args.color == "white" else chess.BLACK
    simulations = args.simulations or settings.mcts_simulations_human

    game = HumanVsAI(
        move_selector,
        human_color=human_color,
        mcts_simulations=simulations,
    )
    game.play()


if __name__ == "__main__":
    main()
