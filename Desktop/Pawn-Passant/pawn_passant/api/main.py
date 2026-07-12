"""FastAPI application entry point."""

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

import chess
from pawn_passant.api.dependencies import get_checkpoint_manager
from pawn_passant.api.games import game_store
from pawn_passant.api.schemas import (
    CreateGameRequest,
    ErrorDetail,
    ErrorResponse,
    GameResponse,
    HealthResponse,
    MoveResponse,
    SubmitMoveRequest,
)
from pawn_passant.config.logging import configure_logging
from pawn_passant.config.settings import get_settings
from pawn_passant.exceptions import (
    CheckpointNotFoundError,
    GameNotFoundError,
    IllegalMoveError,
    PawnPassantError,
    TerminalPositionError,
)
from pawn_passant.training.checkpoint_manager import CheckpointManager

configure_logging()
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="Lightweight chess gameplay API for Pawn Passant",
    version="0.1.0",
)


@app.exception_handler(PawnPassantError)
async def pawn_passant_error_handler(
    _request: Request,
    exc: PawnPassantError,
) -> JSONResponse:
    code_map = {
        IllegalMoveError: "ILLEGAL_MOVE",
        GameNotFoundError: "GAME_NOT_FOUND",
        TerminalPositionError: "TERMINAL_POSITION",
        CheckpointNotFoundError: "CHECKPOINT_NOT_FOUND",
    }
    code = code_map.get(type(exc), "ERROR")
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(
            error=ErrorDetail(code=code, message=str(exc)),
        ).model_dump(),
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", app_name=settings.app_name)


@app.post("/games", response_model=GameResponse, status_code=201)
async def create_game(
    body: CreateGameRequest,
    checkpoint_manager: CheckpointManager = Depends(get_checkpoint_manager),
) -> GameResponse:
    app_settings = get_settings()
    human_color = chess.WHITE if body.human_color == "white" else chess.BLACK
    session = game_store.create_game(
        human_color=human_color,
        checkpoint=body.checkpoint,
        mcts_simulations=body.mcts_simulations,
        checkpoint_manager=checkpoint_manager,
        c_puct=app_settings.mcts_c_puct,
    )
    return game_store._to_game_response(session)


@app.get("/games/{game_id}", response_model=GameResponse)
async def get_game(game_id: str) -> GameResponse:
    session = game_store.get_game(game_id)
    return game_store._to_game_response(session)


@app.post("/games/{game_id}/moves", response_model=MoveResponse)
async def submit_move(game_id: str, body: SubmitMoveRequest) -> MoveResponse:
    return game_store.submit_move(game_id, body.move)


@app.post("/games/{game_id}/resign", response_model=GameResponse)
async def resign_game(game_id: str) -> GameResponse:
    session = game_store.resign(game_id)
    return game_store._to_game_response(session)


@app.delete("/games/{game_id}", status_code=204)
async def delete_game(game_id: str) -> None:
    game_store.delete_game(game_id)
