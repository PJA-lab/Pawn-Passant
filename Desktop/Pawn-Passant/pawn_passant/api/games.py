"""In-memory game store and game logic for the API."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

import chess
from pawn_passant.api.schemas import GameResponse, GameStatus, MoveResponse
from pawn_passant.engine.inference import NetworkInference
from pawn_passant.engine.move_selector import MoveSelector
from pawn_passant.engine.neural_network import PolicyValueNetwork
from pawn_passant.exceptions import GameNotFoundError, IllegalMoveError, TerminalPositionError
from pawn_passant.gameplay.board_display import display_board
from pawn_passant.training.checkpoint_manager import CheckpointManager


@dataclass
class GameSession:
    """Active game session state."""

    game_id: str
    board: chess.Board
    human_color: chess.Color
    move_selector: MoveSelector
    mcts_simulations: int
    move_history: list[str] = field(default_factory=list)
    last_human_move: str | None = None
    last_ai_move: str | None = None
    resigned: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class GameStore:
    """In-memory store for active games."""

    def __init__(self) -> None:
        self._games: dict[str, GameSession] = {}
        self._model_cache: dict[str, PolicyValueNetwork] = {}

    def create_game(
        self,
        human_color: chess.Color,
        checkpoint: str,
        mcts_simulations: int,
        checkpoint_manager: CheckpointManager,
        c_puct: float,
    ) -> GameSession:
        model = self._load_model(checkpoint, checkpoint_manager)
        inference = NetworkInference(model)
        move_selector = MoveSelector(inference, c_puct=c_puct)

        game_id = str(uuid.uuid4())
        session = GameSession(
            game_id=game_id,
            board=chess.Board(),
            human_color=human_color,
            move_selector=move_selector,
            mcts_simulations=mcts_simulations,
        )

        if human_color == chess.BLACK:
            self._make_ai_move(session)

        self._games[game_id] = session
        return session

    def get_game(self, game_id: str) -> GameSession:
        if game_id not in self._games:
            raise GameNotFoundError(f"Game {game_id} not found")
        return self._games[game_id]

    def submit_move(self, game_id: str, move_uci: str) -> MoveResponse:
        session = self.get_game(game_id)

        if session.resigned or session.board.is_game_over(claim_draw=True):
            raise TerminalPositionError("Game is already over")

        if session.board.turn != session.human_color:
            raise IllegalMoveError("Not human's turn")

        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError as exc:
            raise IllegalMoveError(f"Invalid UCI format: {move_uci}") from exc

        if move not in session.board.legal_moves:
            raise IllegalMoveError(f"The move {move_uci} is not legal in the current position.")

        session.board.push(move)
        session.move_history.append(move_uci)
        session.last_human_move = move_uci

        ai_move = None
        if not session.board.is_game_over(claim_draw=True):
            ai_move = self._make_ai_move(session)

        return self._to_move_response(session, move_uci, ai_move)

    def resign(self, game_id: str) -> GameSession:
        session = self.get_game(game_id)
        session.resigned = True
        return session

    def delete_game(self, game_id: str) -> None:
        if game_id not in self._games:
            raise GameNotFoundError(f"Game {game_id} not found")
        del self._games[game_id]

    def _make_ai_move(self, session: GameSession) -> str:
        move, _ = session.move_selector.select_move(
            session.board,
            num_simulations=session.mcts_simulations,
            temperature=0.0,
            add_root_noise=False,
            move_number=len(session.move_history) // 2 + 1,
        )
        session.board.push(move)
        uci = move.uci()
        session.move_history.append(uci)
        session.last_ai_move = uci
        return uci

    def _load_model(self, checkpoint: str, manager: CheckpointManager) -> PolicyValueNetwork:
        if checkpoint in self._model_cache:
            return self._model_cache[checkpoint]

        if checkpoint == "best":
            model, _, _ = manager.load_best()
        else:
            from pathlib import Path

            path = Path(checkpoint)
            model, _, _ = manager.load_checkpoint(path)

        self._model_cache[checkpoint] = model
        return model

    def _to_move_response(
        self,
        session: GameSession,
        human_move: str,
        ai_move: str | None,
    ) -> MoveResponse:
        base = self._to_game_response(session)
        data = base.model_dump()
        data["human_move"] = human_move
        data["ai_move"] = ai_move
        return MoveResponse(**data)

    def _to_game_response(self, session: GameSession) -> GameResponse:
        status, termination = self._get_status(session)
        result = (
            session.board.result(claim_draw=True)
            if session.board.is_game_over(claim_draw=True)
            else "*"
        )
        if session.resigned:
            result = "0-1" if session.human_color == chess.WHITE else "1-0"
            status = GameStatus.RESIGNED
            termination = "resignation"

        return GameResponse(
            game_id=session.game_id,
            fen=session.board.fen(),
            board_ascii=display_board(session.board),
            status=status,
            result=result,
            termination_reason=termination,
            move_history=list(session.move_history),
            human_color="white" if session.human_color == chess.WHITE else "black",
            is_game_over=session.resigned or session.board.is_game_over(claim_draw=True),
            is_check=session.board.is_check(),
            last_human_move=session.last_human_move,
            last_ai_move=session.last_ai_move,
        )

    @staticmethod
    def _get_status(session: GameSession) -> tuple[GameStatus, str | None]:
        if session.resigned:
            return GameStatus.RESIGNED, "resignation"
        board = session.board
        if board.is_checkmate():
            return GameStatus.CHECKMATE, "checkmate"
        if board.is_stalemate():
            return GameStatus.STALEMATE, "stalemate"
        if board.is_game_over(claim_draw=True):
            return GameStatus.DRAW, "draw"
        return GameStatus.ONGOING, None


game_store = GameStore()
