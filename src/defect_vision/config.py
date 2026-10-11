"""All settings come from environment variables (or a .env file), so the same code runs on a laptop,
in Docker Compose and in Kubernetes. Every external service has an offline default."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "defect-vision"

    # --- API side ---
    database_url: str = "sqlite:///./defects.db"          # postgresql+psycopg://user:pass@host:5432/db in production
    redis_url: str | None = None                          # empty = in-memory cache (single process only)
    alert_dedupe_seconds: int = 120                       # the same defect seen on many frames alerts once
    min_confidence: float = 0.5
    s3_bucket: str | None = None                          # empty = images saved under local_artifact_dir
    local_artifact_dir: str = "./artifacts"
    aws_region: str = "us-east-1"
    llm_provider: str = "mock"                            # mock | bedrock
    bedrock_model_id: str | None = None                   # any chat model enabled in your Bedrock account
    embeddings_provider: str = "hash"                     # hash | titan
    titan_embed_model_id: str = "amazon.titan-embed-text-v2:0"
    manuals_dir: str = "./data/manuals"
    alert_webhook_url: str | None = None                  # Slack/Teams-style incoming webhook
    otel_exporter_otlp_endpoint: str | None = None

    # --- Camera pipeline side ---
    api_url: str = "http://localhost:8000"
    station_id: str = "STATION-01"
    camera_id: str = "CAM-01"
    camera_source: str = "0"                              # rtsp://..., a video file, or a webcam index
    zones_file: str = "./config/station_zones.json"
    detector: str = "classic"                             # classic | torch
    reference_image: str | None = None                    # known-good image for the classic detector
    model_path: str | None = None                         # trained weights for the torch detector
    model_labels: str = "scratch,dent,crack,paint_run,missing_part"
    process_fps: float = 2.0

    @property
    def labels(self) -> list[str]:
        return [label.strip() for label in self.model_labels.split(",") if label.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
