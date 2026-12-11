from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Device = Literal["cpu", "cuda"]
DetectionState = Literal["disabled", "waiting_camera", "loading", "running", "error"]


class DetectionSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    confidence: float = Field(default=0.35, ge=0.05, le=0.95)
    image_size: Literal[320, 416, 512, 640, 768, 960] = 416


class PersonDetection(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    detected_at: datetime


class DetectionStatus(BaseModel):
    settings: DetectionSettings
    revision: int
    state: DetectionState
    device: Device | None = None
    frame_id: int | None = None
    detected_at: datetime | None = None
    visible_count: int | None = None
    people: tuple[PersonDetection, ...] = ()
    inference_fps: float | None = None
    processing_ms: float | None = None
    error: str | None = None
