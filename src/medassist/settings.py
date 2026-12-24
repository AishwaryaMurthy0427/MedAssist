from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class AppConfig(BaseModel):
    mode: str = "deterministic"
    llm_model: str | None = None
    step_limit: int = 8
    llm_host: str = "http://localhost:11434"
    llm_timeout: float = 120.0
    llm_parser: bool = True
    llm_explainer: bool = True
    freshness_max_age_days: int = 90  # a policy choice, not a measurement
    vision_model: str | None = "moondream:1.8b"  # photo pointers in the injury check
    vision_timeout: float = 180.0


class ScopeConfig(BaseModel):
    scope_top_n: int = 400
    include_otc: bool = True
    one_label_per_ingredient_set: bool = True


class RegionConfig(BaseModel):
    region: str = "FR"
    numbers_verified: bool = False
    regions: dict = {}


class RetrievalConfig(BaseModel):
    top_k: int = 10
    rrf_constant: int = 60
    chunk_chars: int = 1200
    overlap_chars: int = 150
    min_chunk_chars: int = 40
    max_ingredients: int = 4
    candidates: int = 50
    rerank_top: int = 10


class Settings(BaseSettings):
    """Values come from configs/*.yaml; MEDASSIST_* env vars override the app section."""

    model_config = SettingsConfigDict(env_prefix="MEDASSIST_")

    app: AppConfig = AppConfig()
    scope: ScopeConfig = ScopeConfig()
    region: RegionConfig = RegionConfig()
    retrieval: RetrievalConfig = RetrievalConfig()


def _read(name):
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def load_settings():
    return Settings(
        app=AppConfig(**_read("app")),
        scope=ScopeConfig(**_read("scope")),
        region=RegionConfig(**_read("region")),
        retrieval=RetrievalConfig(**_read("retrieval")),
    )
