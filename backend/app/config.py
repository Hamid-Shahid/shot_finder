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


class SearchConfig(BaseModel):
    results: int = 20
    said_minimum: float = 0.45
    shown_minimum: float = 0.05


class AppConfig(BaseModel):
    hindi_speech: ModelConfig
    english_speech: ModelConfig
    language_detector: ModelConfig
    image_search: ModelConfig
    text_search: ModelConfig
    indexing: IndexingConfig = IndexingConfig()
    search: SearchConfig = SearchConfig()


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
