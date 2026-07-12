"""Pydantic schemas for the gameplay API."""

from enum import StrEnum

from pydantic import BaseModel, Field


class HumanColor(StrEnum):
    WHITE = "white"
    BLACK = "black"


class CreateGameRequest(BaseModel):
    human_color: HumanColor = HumanColor.WHITE
    checkpoint: str = "best"
    mcts_simulations: int = Field(default=50, ge=1, le=1000)


class SubmitMoveRequest(BaseModel):
    move: str = Field(..., min_length=4, max_length=5)


class GameStatus(StrEnum):
    ONGOING = "ongoing"
    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    DRAW = "draw"
    RESIGNED = "resigned"


class GameResponse(BaseModel):
    game_id: str
    fen: str
    board_ascii: str
    status: GameStatus
    result: str
    termination_reason: str | None = None
    move_history: list[str]
    human_color: str
    is_game_over: bool
    is_check: bool
    last_human_move: str | None = None
    last_ai_move: str | None = None


class MoveResponse(GameResponse):
    human_move: str
    ai_move: str | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
