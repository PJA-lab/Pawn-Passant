"""Candidate versus best model evaluation."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import chess.pgn

import chess
from pawn_passant.chess.game_result import outcome_from_board
from pawn_passant.config.logging import get_logger
from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.move_selector import MoveSelector
from pawn_passant.engine.neural_network import PolicyValueNetwork
from pawn_passant.exceptions import ModelEvaluationError

logger = get_logger(__name__)


@dataclass
class EvaluationGameResult:
    """Result of a single evaluation game."""

    game_id: str
    candidate_color: chess.Color
    result: str
    termination: str
    move_count: int
    pgn: str


@dataclass
class EvaluationResult:
    """Aggregate evaluation results."""

    candidate_wins: int
    candidate_losses: int
    draws: int
    score_rate: float
    promoted: bool
    games: list[EvaluationGameResult]
    candidate_as_white_wins: int
    candidate_as_black_wins: int
    internal_elo_estimate: float | None


class ModelEvaluator:
    """Evaluate candidate model against best model."""

    def __init__(
        self,
        candidate_inference: NetworkInference,
        best_inference: NetworkInference,
        c_puct: float = 1.5,
        max_plies: int = 160,
    ) -> None:
        self.candidate_selector = MoveSelector(candidate_inference, c_puct=c_puct)
        self.best_selector = MoveSelector(best_inference, c_puct=c_puct)
        self.max_plies = max_plies

    def evaluate(
        self,
        num_games: int,
        mcts_simulations: int,
        promotion_threshold: float = 0.55,
    ) -> EvaluationResult:
        """Play evaluation games alternating candidate colors."""
        if num_games <= 0:
            raise ModelEvaluationError("Number of evaluation games must be positive")

        games: list[EvaluationGameResult] = []
        candidate_wins = 0
        candidate_losses = 0
        draws = 0
        candidate_as_white_wins = 0
        candidate_as_black_wins = 0

        for game_idx in range(num_games):
            candidate_color = chess.WHITE if game_idx % 2 == 0 else chess.BLACK
            game_result = self._play_evaluation_game(
                candidate_color=candidate_color,
                mcts_simulations=mcts_simulations,
            )
            games.append(game_result)

            if game_result.result == "1/2-1/2":
                draws += 1
            elif (game_result.result == "1-0" and candidate_color == chess.WHITE) or (
                game_result.result == "0-1" and candidate_color == chess.BLACK
            ):
                candidate_wins += 1
                if candidate_color == chess.WHITE:
                    candidate_as_white_wins += 1
                else:
                    candidate_as_black_wins += 1
            else:
                candidate_losses += 1

        score = candidate_wins + 0.5 * draws
        score_rate = score / num_games
        promoted = score_rate >= promotion_threshold
        internal_elo = self._estimate_internal_elo(score_rate, num_games)

        logger.info(
            "Evaluation: wins=%d losses=%d draws=%d score_rate=%.3f promoted=%s",
            candidate_wins,
            candidate_losses,
            draws,
            score_rate,
            promoted,
        )

        return EvaluationResult(
            candidate_wins=candidate_wins,
            candidate_losses=candidate_losses,
            draws=draws,
            score_rate=score_rate,
            promoted=promoted,
            games=games,
            candidate_as_white_wins=candidate_as_white_wins,
            candidate_as_black_wins=candidate_as_black_wins,
            internal_elo_estimate=internal_elo,
        )

    def _play_evaluation_game(
        self,
        candidate_color: chess.Color,
        mcts_simulations: int,
    ) -> EvaluationGameResult:
        board = chess.Board()
        game_id = str(uuid.uuid4())
        ply_count = 0
        move_number = 1

        while not board.is_game_over(claim_draw=True) and ply_count < self.max_plies:
            is_candidate_turn = board.turn == candidate_color
            selector = self.candidate_selector if is_candidate_turn else self.best_selector

            move, _ = selector.select_move(
                board,
                num_simulations=mcts_simulations,
                temperature=0.0,
                add_root_noise=False,
                move_number=move_number,
            )

            board.push(move)
            ply_count += 1
            if board.turn == chess.WHITE:
                move_number += 1

        max_plies_reached = ply_count >= self.max_plies and not board.is_game_over(claim_draw=True)
        outcome = outcome_from_board(board, max_plies_reached=max_plies_reached)

        pgn = self._generate_pgn(board, game_id, candidate_color)
        return EvaluationGameResult(
            game_id=game_id,
            candidate_color=candidate_color,
            result=outcome.result,
            termination=outcome.termination.value,
            move_count=ply_count,
            pgn=pgn,
        )

    def _generate_pgn(self, board: chess.Board, game_id: str, candidate_color: chess.Color) -> str:
        game = chess.pgn.Game()
        game.headers["Event"] = "Pawn Passant Evaluation"
        game.headers["GameID"] = game_id
        color_name = "white" if candidate_color == chess.WHITE else "black"
        game.headers["CandidateColor"] = color_name
        if board.is_game_over(claim_draw=True):
            game.headers["Result"] = board.result(claim_draw=True)
        else:
            game.headers["Result"] = "1/2-1/2"

        node = game
        for move in board.move_stack:
            node = node.add_variation(move)  # type: ignore[assignment]

        exporter = chess.pgn.StringExporter(headers=True, variations=False, columns=None)
        return str(game.accept(exporter))

    @staticmethod
    def _estimate_internal_elo(score_rate: float, num_games: int) -> float | None:
        """Estimate internal relative Elo from score rate."""
        if num_games == 0:
            return None
        clamped = max(0.01, min(0.99, score_rate))
        return 400 * math.log10(clamped / (1 - clamped))

    @staticmethod
    def save_evaluation(result: EvaluationResult, output_dir: Path) -> Path:
        """Save evaluation results and PGNs."""
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        summary_path = output_dir / f"evaluation_{timestamp}.json"

        summary = {
            "candidate_wins": result.candidate_wins,
            "candidate_losses": result.candidate_losses,
            "draws": result.draws,
            "score_rate": result.score_rate,
            "promoted": result.promoted,
            "internal_elo_estimate": result.internal_elo_estimate,
            "candidate_as_white_wins": result.candidate_as_white_wins,
            "candidate_as_black_wins": result.candidate_as_black_wins,
        }
        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2)

        for game in result.games:
            pgn_path = output_dir / f"eval_{game.game_id}.pgn"
            pgn_path.write_text(game.pgn, encoding="utf-8")

        return summary_path


def create_evaluator_from_models(
    candidate_model: PolicyValueNetwork,
    best_model: PolicyValueNetwork,
    c_puct: float = 1.5,
    max_plies: int = 160,
) -> ModelEvaluator:
    """Create evaluator from two model instances."""
    return ModelEvaluator(
        candidate_inference=NetworkInference(candidate_model),
        best_inference=NetworkInference(best_model),
        c_puct=c_puct,
        max_plies=max_plies,
    )
