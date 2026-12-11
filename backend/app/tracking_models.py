from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TrackState = Literal["active", "lost", "ended"]
EventType = Literal[
    "person_detected", "person_tracking_started", "person_tracking_updated",
    "person_tracking_lost", "person_tracking_recovered", "person_tracking_ended",
    "employee_selected", "employee_selection_lost", "employee_deselected",
]


class TrackingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    show_trails: bool = True
    recovery_seconds: float = Field(default=1.5, ge=0.2, le=10)


class TrackerParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    track_buffer: int = Field(ge=1, le=300)
    track_high_thresh: float = Field(gt=0, le=1)
    track_low_thresh: float = Field(gt=0, le=1)
    new_track_thresh: float = Field(gt=0, le=1)
    match_thresh: float = Field(gt=0, le=1)
    fuse_score: bool


class TrackingReference(BaseModel):
    """Session-scoped reference for future cash observations and evidence."""

    camera_id: str
    tracking_session_id: str
    track_id: int = Field(gt=0)


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class Position(BaseModel):
    x: float
    y: float


class Track(TrackingReference):
    tracking_status: TrackState
    first_detected_at: datetime
    last_detected_at: datetime
    bounding_box: BoundingBox
    center_position: Position
    confidence: float
    visible_seconds: float
    is_selected_employee: bool
    trajectory: tuple[Position | None, ...]


class TrackingEvent(TrackingReference):
    event_id: str
    event_type: EventType
    timestamp: datetime
    confidence: float
    bounding_box: BoundingBox
    center_position: Position
    tracking_status: TrackState
    is_selected_employee: bool


class TrackingStatus(BaseModel):
    camera_id: str
    tracking_session_id: str | None
    settings: TrackingSettings
    state: Literal["disabled", "waiting_video", "running", "error"]
    frame_id: int | None = None
    frame_width: int | None = None
    frame_height: int | None = None
    device: Literal["cpu", "cuda"] | None = None
    tracking_fps: float | None = None
    processing_ms: float | None = None
    active_count: int | None = None
    lost_count: int | None = None
    tracks: tuple[Track, ...] = ()
    employee: Track | None = None
    error: str | None = None


class TrackingMessage(BaseModel):
    status: TrackingStatus
    events: tuple[TrackingEvent, ...]
