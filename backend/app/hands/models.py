from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..tracking_models import BoundingBox, Position

Handedness = Literal["left", "right", "unknown"]
Gesture = Literal[
    "OPEN_HAND", "CLOSED_HAND", "PINCH", "GRASP_CANDIDATE", "RELEASE_CANDIDATE",
    "HAND_APPROACH", "HAND_SEPARATION", "COUNTING_CANDIDATE", "UNKNOWN",
]
InteractionState = Literal[
    "IDLE", "APPROACHING", "PROXIMITY", "SEPARATING", "INTERACTION_COMPLETED", "UNCERTAIN",
]
HandEventType = Literal[
    "hand_detected", "hand_tracking_started", "hand_tracking_updated", "hand_tracking_lost",
    "hand_tracking_recovered", "hand_tracking_ended", "hand_associated", "hand_association_uncertain",
    "hand_gesture_changed", "hand_interaction_started", "hand_interaction_completed",
    "hand_interaction_uncertain",
]


class HandSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = False
    show_landmarks: bool = True
    show_trails: bool = False
    strategy: Literal["roi", "full", "hybrid"] = "hybrid"
    target_fps: int = Field(default=12, ge=1, le=20)
    detection_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    presence_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    handedness_threshold: float = Field(default=0.65, ge=0.5, le=0.99)
    recovery_seconds: float = Field(default=0.75, ge=0.2, le=3)
    rotation: Literal[0, 90, 180, 270] = 0
    mirrored: bool = False


class Landmark(Position):
    z: float


class Observation(BaseModel):
    handedness: Handedness
    handedness_confidence: float | None = None
    bounding_box: BoundingBox
    center_position: Position
    landmarks: tuple[Landmark, ...] = Field(min_length=21, max_length=21)


class Hand(Observation):
    camera_id: str
    tracking_session_id: str | None
    person_track_id: int | None = None
    hand_track_id: int
    association_confidence: float | None = None
    association_status: Literal["associated", "uncertain", "unassigned"] = "unassigned"
    tracking_status: Literal["active", "lost", "ended"] = "active"
    is_employee: bool = False
    velocity_px_s: float | None = None
    direction_degrees: float | None = None
    gesture: Gesture = "UNKNOWN"
    gesture_confidence: float | None = None
    trajectory: tuple[Position | None, ...] = ()


class Interaction(BaseModel):
    interaction_id: str
    tracking_session_id: str
    employee_track_id: int
    other_track_id: int
    employee_hand_id: int
    other_hand_id: int
    state: InteractionState
    started_at: datetime
    ended_at: datetime | None = None


class HandEvent(BaseModel):
    event_id: str
    event_type: HandEventType
    timestamp: datetime
    camera_id: str
    tracking_session_id: str | None
    frame_id: int
    hand_track_id: int | None = None
    person_track_id: int | None = None
    handedness: Handedness | None = None
    bounding_box: BoundingBox | None = None
    landmarks: tuple[Landmark, ...] | None = None
    center_position: Position | None = None
    gesture: Gesture | None = None
    gesture_confidence: float | None = None
    association_confidence: float | None = None
    tracking_status: Literal["active", "lost", "ended"] | None = None
    interaction: Interaction | None = None


class HandStatus(BaseModel):
    settings: HandSettings
    settings_revision: int = 0
    state: Literal["disabled", "waiting_video", "running", "error"]
    camera_id: str = "camera-1"
    tracking_session_id: str | None = None
    frame_id: int | None = None
    timestamp: datetime | None = None
    hands: tuple[Hand, ...] = ()
    interactions: tuple[Interaction, ...] = ()
    inference_ms: float | None = None
    fps: float | None = None
    device: Literal["cpu"] | None = None
    error: str | None = None


class SampleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmed: Literal[True]


class SavedSample(BaseModel):
    sample_id: str
    metadata_url: str
