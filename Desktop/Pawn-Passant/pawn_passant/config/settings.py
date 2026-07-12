"""Application configuration."""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from pawn_passant.exceptions import InvalidConfigurationError


class Settings(BaseSettings):
    """Application settings loaded from environment and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = Field(default="Pawn Passant", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    random_seed: int = Field(default=42, alias="RANDOM_SEED")

    model_channels: int = Field(default=64, alias="MODEL_CHANNELS")
    residual_blocks: int = Field(default=4, alias="RESIDUAL_BLOCKS")

    mcts_c_puct: float = Field(default=1.5, alias="MCTS_C_PUCT")
    mcts_simulations_self_play: int = Field(default=50, alias="MCTS_SIMULATIONS_SELF_PLAY")
    mcts_simulations_evaluation: int = Field(default=100, alias="MCTS_SIMULATIONS_EVALUATION")
    mcts_simulations_human: int = Field(default=50, alias="MCTS_SIMULATIONS_HUMAN")

    dirichlet_alpha: float = Field(default=0.3, alias="DIRICHLET_ALPHA")
    dirichlet_epsilon: float = Field(default=0.25, alias="DIRICHLET_EPSILON")
    temperature: float = Field(default=1.0, alias="TEMPERATURE")
    temperature_move_cutoff: int = Field(default=30, alias="TEMPERATURE_MOVE_CUTOFF")

    self_play_games_per_cycle: int = Field(default=4, alias="SELF_PLAY_GAMES_PER_CYCLE")
    max_game_plies: int = Field(default=160, alias="MAX_GAME_PLIES")

    replay_buffer_capacity: int = Field(default=10000, alias="REPLAY_BUFFER_CAPACITY")
    training_batch_size: int = Field(default=32, alias="TRAINING_BATCH_SIZE")
    training_epochs: int = Field(default=1, alias="TRAINING_EPOCHS")
    learning_rate: float = Field(default=0.001, alias="LEARNING_RATE")
    weight_decay: float = Field(default=0.0001, alias="WEIGHT_DECAY")
    gradient_clip_norm: float = Field(default=1.0, alias="GRADIENT_CLIP_NORM")

    evaluation_games: int = Field(default=4, alias="EVALUATION_GAMES")
    promotion_score_threshold: float = Field(default=0.55, alias="PROMOTION_SCORE_THRESHOLD")

    model_directory: Path = Field(default=Path("models"), alias="MODEL_DIRECTORY")
    data_directory: Path = Field(default=Path("data"), alias="DATA_DIRECTORY")

    @field_validator("model_directory", "data_directory", mode="before")
    @classmethod
    def _path_from_str(cls, value: str | Path) -> Path:
        return Path(value)

    @field_validator("promotion_score_threshold")
    @classmethod
    def _validate_threshold(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise InvalidConfigurationError(
                f"PROMOTION_SCORE_THRESHOLD must be between 0 and 1, got {value}"
            )
        return value

    @field_validator("training_batch_size", "replay_buffer_capacity")
    @classmethod
    def _validate_positive(cls, value: int) -> int:
        if value <= 0:
            raise InvalidConfigurationError(f"Value must be positive, got {value}")
        return value

    @property
    def best_model_dir(self) -> Path:
        return self.model_directory / "best"

    @property
    def candidate_model_dir(self) -> Path:
        return self.model_directory / "candidates"

    @property
    def archive_model_dir(self) -> Path:
        return self.model_directory / "archive"

    @property
    def replay_buffer_dir(self) -> Path:
        return self.data_directory / "replay_buffers"

    @property
    def metrics_dir(self) -> Path:
        return self.data_directory / "metrics"

    @property
    def sample_games_dir(self) -> Path:
        return self.data_directory / "sample_games"


def get_settings() -> Settings:
    """Return application settings singleton."""
    return Settings()
