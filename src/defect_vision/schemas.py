"""The JSON shapes that travel between the camera pipeline, the API and the station screens."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class Severity(str, Enum):
    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"


class DefectStatus(str, Enum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


class BBox(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class DefectIn(BaseModel):
    """One defect found by a camera, as the pipeline posts it to POST /defects."""

    station_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    camera_id: str = Field(min_length=1, max_length=64)
    vehicle_id: str = Field(min_length=1, max_length=64)
    part: str = Field(min_length=1, max_length=64)
    defect_type: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BBox | None = None
    detected_at: datetime | None = None
    image_b64: str | None = Field(default=None, description="JPEG snapshot of the defect, base64-encoded")


class DefectOut(BaseModel):
    id: str
    station_id: str
    camera_id: str
    vehicle_id: str
    part: str
    defect_type: str
    confidence: float
    severity: Severity
    status: DefectStatus
    bbox: dict | None = None
    image_url: str | None = None
    detected_at: datetime
    created_at: datetime
    acknowledged_by: str | None = None
    acknowledged_at: datetime | None = None
    investigation: dict | None = None


class DefectAccepted(BaseModel):
    id: str
    severity: Severity
    duplicate: bool
    alerted: bool


class AckIn(BaseModel):
    worker_id: str = Field(min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=500)
