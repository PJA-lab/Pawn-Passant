"""Self-play game generation."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chess.pgn

import chess
from pawn_passant.chess.board_encoder import encode_board
from pawn_passant.chess.game_result import outcome_from_board, value_for_player
from pawn_passant.config.logging import get_logger
from pawn_passant.engine.move_selector import MoveSelector
from pawn_passant.training.experience import TrainingExperience

logger = get_logger(__name__)


@dataclass
class SelfPlayGameMetadata:
    """Metadata for a self-play game."""

    game_id: str
    checkpoint: str
    result: str
    termination: str
    move_count: int
    timestamp: str
    random_seed: int
    mcts_simulations: int


@dataclass
class SelfPlayResult:
    """Result of a self-play game."""

    metadata: SelfPlayGameMetadata
    experiences: list[TrainingExperience]
    pgn: str


class SelfPlayWorker:
    """Generate self-play games using MCTS-guided move selection."""

    def __init__(
        self,
        move_selector: MoveSelector,
        max_plies: int = 160,
        mcts_simulations: int = 50,
        temperature: float = 1.0,
        temperature_cutoff: int = 30,
    ) -> None:
        self.move_selector = move_selector
        self.max_plies = max_plies
        self.mcts_simulations = mcts_simulations
        self.temperature = temperature
        self.temperature_cutoff = temperature_cutoff

    def play_game(
        self,
        checkpoint_name: str = "best",
        random_seed: int = 42,
        game_id: str | None = None,
    ) -> SelfPlayResult:
        """Play one complete self-play game."""
        game_id = game_id or str(uuid.uuid4())
        board = chess.Board()
        move_number = 1
        ply_count = 0

        raw_states: list[dict[str, Any]] = []

        while not board.is_game_over(claim_draw=True) and ply_count < self.max_plies:
            move, info = self.move_selector.select_move(
                board,
                num_simulations=self.mcts_simulations,
                temperature=self.temperature,
                add_root_noise=True,
                move_number=move_number,
                temperature_cutoff=self.temperature_cutoff,
            )

            raw_states.append(
                {
                    "board_state": encode_board(board).numpy(),
                    "policy_target": info["visit_policy"],
                    "move_number": move_number,
                    "player_to_move": board.turn == chess.WHITE,
                }
            )

            board.push(move)
            ply_count += 1
            if board.turn == chess.WHITE:
                move_number += 1

        max_plies_reached = ply_count >= self.max_plies and not board.is_game_over(claim_draw=True)
        outcome = outcome_from_board(board, max_plies_reached=max_plies_reached)

        experiences: list[TrainingExperience] = []
        for state in raw_states:
            player = chess.WHITE if state["player_to_move"] else chess.BLACK
            value = value_for_player(outcome, player)
            exp = TrainingExperience(
                board_state=state["board_state"],
                policy_target=state["policy_target"],
                value_target=value,
                move_number=state["move_number"],
                game_id=game_id,
                player_to_move=state["player_to_move"],
            )
            experiences.append(exp)

        pgn = self._generate_pgn(board, game_id, checkpoint_name)
        metadata = SelfPlayGameMetadata(
            game_id=game_id,
            checkpoint=checkpoint_name,
            result=outcome.result,
            termination=outcome.termination.value,
            move_count=ply_count,
            timestamp=datetime.now(UTC).isoformat(),
            random_seed=random_seed,
            mcts_simulations=self.mcts_simulations,
        )

        logger.info(
            "Self-play game %s finished: %s (%s, %d plies)",
            game_id,
            outcome.result,
            outcome.termination.value,
            ply_count,
        )

        return SelfPlayResult(metadata=metadata, experiences=experiences, pgn=pgn)

    def _generate_pgn(self, board: chess.Board, game_id: str, checkpoint: str) -> str:
        game = chess.pgn.Game()
        game.headers["Event"] = "Pawn Passant Self-Play"
        game.headers["Site"] = "Local"
        game.headers["GameID"] = game_id
        game.headers["Model"] = checkpoint
        if board.is_game_over(claim_draw=True):
            game.headers["Result"] = board.result(claim_draw=True)
        else:
            game.headers["Result"] = "*"

        node = game
        replay_board = chess.Board()
        for move in board.move_stack:
            node = node.add_variation(move)  # type: ignore[assignment]
            replay_board.push(move)

        exporter = chess.pgn.StringExporter(headers=True, variations=False, columns=None)
        return str(game.accept(exporter))

    @staticmethod
    def save_game(result: SelfPlayResult, output_dir: Path) -> None:
        """Save PGN and metadata for a self-play game."""
        output_dir.mkdir(parents=True, exist_ok=True)
        pgn_path = output_dir / f"{result.metadata.game_id}.pgn"
        pgn_path.write_text(result.pgn, encoding="utf-8")

        meta_path = output_dir / f"{result.metadata.game_id}.json"
        with meta_path.open("w", encoding="utf-8") as file:
            json.dump(asdict(result.metadata), file, indent=2)
