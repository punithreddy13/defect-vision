from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from defect_vision.api.main import create_app
from defect_vision.config import Settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        local_artifact_dir=str(tmp_path / "artifacts"),
        manuals_dir=str(ROOT / "data" / "manuals"),
        redis_url=None, s3_bucket=None, alert_webhook_url=None,
        llm_provider="mock", embeddings_provider="hash",
    )


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def defect(**overrides) -> dict:
    payload = {"station_id": "STATION-01", "camera_id": "CAM-01", "vehicle_id": "1FTTEST0000000001",
               "part": "front_bumper", "defect_type": "dent", "confidence": 0.9,
               "bbox": {"x": 10, "y": 20, "w": 30, "h": 40}}
    payload.update(overrides)
    return payload
