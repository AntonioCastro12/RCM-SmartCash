from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

Split = Literal["train", "val", "test"]
DatasetState = Literal["pending", "approved", "rejected"]
RecognitionState = Literal["UNKNOWN", "CANDIDATE", "RECOGNIZED", "LOW_CONFIDENCE", "OCCLUDED", "REVIEW_REQUIRED"]


class Box(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(gt=0)
    y2: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        if not (self.x1 < self.x2 and self.y1 < self.y2):
            raise ValueError("El recuadro debe tener área positiva.")
        return self


class Annotation(BaseModel):
    class_id: str
    box: Box
    side: Literal["front", "back", "unknown"] = "unknown"
    folded: bool = False
    occluded: bool = False
    overlapping: bool = False


class Acquisition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    authorized: Literal[True]
    source: str = Field(min_length=1, max_length=200, pattern=r".*\S.*")
    license: str = Field(min_length=1, max_length=300, pattern=r".*\S.*")
    session: str | None = Field(default=None, max_length=100)
    specimen: str | None = Field(default=None, max_length=100)
    split: Split = "train"


class Edit(BaseModel):
    revision: int = Field(ge=0)
    annotations: list[Annotation] = Field(max_length=300)
    approved: bool = False


class Sample(BaseModel):
    id: UUID
    filename: str
    width: int
    height: int
    digest: str
    acquisition: Acquisition
    status: DatasetState = "pending"
    created_at: datetime
    frame_id: int | None = None
    captured_at: datetime | None = None
    annotations: list[Annotation] = Field(default_factory=list)
    revision: int = 0


class CashObject(BaseModel):
    object_id: str
    box: Box
    class_id: str | None = None
    kind: Literal["banknote", "coin", "unknown"]
    state: RecognitionState
    methods: list[str]
    score: float | None = None
    score_type: Literal["heuristic", "model_uncalibrated"] | None = None
    model_id: str | None = None
    cash_track_id: int | None = None
    hand_track_id: int | None = None
    person_track_id: int | None = None
    tracking_session_id: str | None = None
    association: Literal["unassigned", "nearby", "uncertain"] = "unassigned"


class CashSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    target_fps: int = Field(default=3, ge=1, le=8)
    scope: Literal["hybrid", "hands", "full"] = "hybrid"
    ocr_enabled: bool = True
    tiled_inference: bool = False
    active_learning_capture: bool = False
    inference_imgsz: Literal[416, 512, 640, 960] = 640


class CashStatus(BaseModel):
    settings: CashSettings
    state: Literal["disabled", "waiting_video", "running", "error"]
    camera_id: str = "camera-1"
    frame_id: int | None = None
    timestamp: datetime | None = None
    objects: tuple[CashObject, ...] = ()
    processing_ms: float | None = None
    fps: float | None = None
    references: int = 0
    ocr_available: bool = False
    model_id: str | None = None
    model_version: str | None = None
    error: str | None = None


class ReviewRequest(Acquisition):
    frame_id: int
    annotations: list[Annotation] = Field(max_length=300)
