"""Settings: secrets come from .env, model choices come from config.yaml."""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent


class ModelConfig(BaseModel):
    provider: str
    model: str


class IndexingConfig(BaseModel):
    frame_every_seconds: float = 5
    same_frame_difference: float = 4


class SaidMatch(BaseModel):
    start: float
    checked: float
    meaning: float
    words: float
    missing: float
    short: float


class ShownMatch(BaseModel):
    start: float
    picture: float


class SearchConfig(BaseModel):
    said_match: SaidMatch
    shown_match: ShownMatch


class AppConfig(BaseModel):
    hindi_speech: ModelConfig
    english_speech: ModelConfig
    language_detector: ModelConfig
    image_search: ModelConfig
    text_search: ModelConfig
    match_check: ModelConfig
    search: SearchConfig
    indexing: IndexingConfig = IndexingConfig()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_DIR / ".env", extra="ignore")

    database_url: str
    data_dir: Path = PROJECT_DIR / "data"
    config_file: Path = BACKEND_DIR / "config.yaml"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def temp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def clips_dir(self) -> Path:
        return self.data_dir / "clips"


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_config() -> AppConfig:
    return AppConfig.model_validate(yaml.safe_load(get_settings().config_file.read_text()))
