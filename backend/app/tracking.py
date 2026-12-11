from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from time import perf_counter
from uuid import uuid4

from .byte_tracker import ByteTrack, PersonTracker, read_tracker_parameters
from .detection_models import Device, PersonDetection
from .tracking_models import (
    BoundingBox, EventType, Position, Track, TrackingEvent, TrackingReference,
    TrackingSettings, TrackingStatus,
)

CAMERA_ID = "camera-1"


@dataclass
class TrackRecord:
    track: Track
    last_seen: float
    last_event: float


class SelectionError(Exception):
    pass


class TrackingService:
    def __init__(self, factory: Callable[[], PersonTracker] | None = None):
        self._lock = RLock()
        self._factory = factory
        self._tracker: PersonTracker | None = None
        self._settings = TrackingSettings()
        self._session: str | None = None
        self._source: int | None = None
        self._tracks: dict[int, TrackRecord] = {}
        self._employee: Track | None = None
        self._events: deque[tuple[int, TrackingEvent]] = deque(maxlen=120)
        self._event_sequence = 0
        self._frame: tuple[int, int, int, Device, float, float | None] | None = None
        self._completions: deque[float] = deque(maxlen=300)
        self._error: str | None = None
        self._confidence = 0.10

    @property
    def inference_confidence(self) -> float | None:
        with self._lock:
            return self._confidence if self._settings.enabled and not self._error else None

    def configure(self, settings: TrackingSettings) -> None:
        with self._lock:
            if settings.enabled != self._settings.enabled:
                self.reset()
            self._settings = settings

    def reset(self) -> None:
        with self._lock:
            now = datetime.now(timezone.utc)
            for record in self._tracks.values():
                self._end(record.track, now)
            self._tracks.clear()
            self._session = None
            self._source = None
            self._tracker = None
            self._frame = None
            self._error = None
            self._completions.clear()

    def invalidate(self, source: int | None) -> None:
        with self._lock:
            if self._source is not None and self._source != source:
                self.reset()

    def fail(self) -> None:
        with self._lock:
            self.reset()
            self._error = "ByteTrack no pudo procesar el fotograma. Reinicia el seguimiento."

    def _start(self, source: int) -> bool:
        try:
            if self._factory is None:
                parameters = read_tracker_parameters()
                self._confidence = parameters.track_low_thresh
                self._tracker = ByteTrack(parameters)
            else:
                self._tracker = self._factory()
        except (ImportError, OSError, ValueError):
            self._error = "No se pudo iniciar ByteTrack. Revisa las dependencias y config/bytetrack.yaml."
            return False
        self._source = source
        self._session = str(uuid4())
        return True

    def process(
        self, source: int, frame_id: int, width: int, height: int, people: tuple[PersonDetection, ...],
        device: Device, started: float,
    ) -> TrackingStatus:
        with self._lock:
            if not self._settings.enabled or self._error:
                return self.status()
            self.invalidate(source)
            if self._tracker is None and not self._start(source):
                return self.status()
            assert self._tracker is not None and self._session is not None
            now = datetime.now(timezone.utc)
            seen = perf_counter()
            expired = {
                track_id for track_id, record in self._tracks.items()
                if seen - record.last_seen >= self._settings.recovery_seconds
            }
            if expired:
                self._tracker.discard(expired)
                for track_id in expired:
                    self._end(self._tracks.pop(track_id).track, now)

            active = self._tracker.update(people)
            for track_id, record in self._tracks.items():
                if track_id not in active and record.track.tracking_status == "active":
                    record.track = record.track.model_copy(update={"tracking_status": "lost"})
                    self._emit("person_tracking_lost", record.track, now)
                    if record.track.is_selected_employee:
                        self._employee = record.track
                        self._emit("employee_selection_lost", record.track, now)

            for track_id, person in active.items():
                self._observe(track_id, person, seen, now)

            completed = perf_counter()
            self._completions.append(completed)
            while len(self._completions) > 2 and completed - self._completions[1] >= 2:
                self._completions.popleft()
            span = completed - self._completions[0]
            fps = round((len(self._completions) - 1) / span, 1) if span >= 1 else None
            self._frame = frame_id, width, height, device, round((completed - started) * 1000, 1), fps
            return self.status()

    def _observe(self, track_id: int, person: PersonDetection, seen: float, now: datetime) -> None:
        previous = self._tracks.get(track_id)
        selected = previous is not None and previous.track.is_selected_employee
        recovered = previous is not None and previous.track.tracking_status == "lost"
        center = Position(x=(person.x1 + person.x2) / 2, y=(person.y1 + person.y2) / 2)
        trail = previous.track.trajectory if previous else ()
        if recovered:
            trail += (None,)
        duration = previous.track.visible_seconds if previous else 0.0
        if previous and not recovered:
            duration += seen - previous.last_seen
        track = Track(
            camera_id=CAMERA_ID, tracking_session_id=self._session, track_id=track_id,
            tracking_status="active", first_detected_at=previous.track.first_detected_at if previous else now,
            last_detected_at=now, bounding_box=BoundingBox(**person.model_dump(include={"x1","x2","y1","y2"})),
            center_position=center, confidence=person.confidence, visible_seconds=duration,
            is_selected_employee=selected, trajectory=(*trail, center)[-24:],
        )
        if previous is None:
            self._emit("person_detected", track, now)
            self._emit("person_tracking_started", track, now)
        elif recovered:
            self._emit("person_tracking_recovered", track, now)
        elif seen - previous.last_event >= 1:
            self._emit("person_tracking_updated", track, now)
        else:
            self._tracks[track_id] = TrackRecord(track, seen, previous.last_event)
            if selected:
                self._employee = track
            return
        self._tracks[track_id] = TrackRecord(track, seen, seen)
        if selected:
            self._employee = track

    def select(self, reference: TrackingReference) -> None:
        with self._lock:
            record = self._tracks.get(reference.track_id)
            if (
                reference.camera_id != CAMERA_ID or reference.tracking_session_id != self._session
                or record is None or record.track.tracking_status != "active"
            ):
                raise SelectionError("La trayectoria ya no está activa. Selecciona a una persona visible.")
            if record.track.is_selected_employee:
                return
            self.deselect()
            record.track = record.track.model_copy(update={"is_selected_employee": True})
            self._employee = record.track
            self._emit("employee_selected", record.track, datetime.now(timezone.utc))

    def deselect(self) -> None:
        with self._lock:
            if self._employee is None:
                return
            old = self._employee.model_copy(update={"is_selected_employee": False})
            if old.tracking_session_id == self._session and old.track_id in self._tracks:
                self._tracks[old.track_id].track = old
            self._employee = None
            self._emit("employee_deselected", old, datetime.now(timezone.utc))

    def _end(self, track: Track, now: datetime) -> None:
        ended = track.model_copy(update={"tracking_status": "ended"})
        self._emit("person_tracking_ended", ended, now)
        if track.is_selected_employee:
            if track.tracking_status == "active":
                self._emit("employee_selection_lost", ended, now)
            self._employee = ended

    def _emit(self, kind: EventType, track: Track, when: datetime) -> None:
        self._event_sequence += 1
        self._events.append((self._event_sequence, TrackingEvent(
            **track.model_dump(include=set(TrackingReference.model_fields) | {
                "confidence", "bounding_box", "center_position", "tracking_status", "is_selected_employee",
            }),
            event_id=str(uuid4()), event_type=kind, timestamp=when,
        )))

    def status(self) -> TrackingStatus:
        with self._lock:
            state = "disabled"
            if self._settings.enabled:
                state = "error" if self._error else ("running" if self._frame else "waiting_video")
            values = {}
            if self._frame is not None:
                frame_id, width, height, device, elapsed, fps = self._frame
                tracks = tuple(record.track for record in self._tracks.values())
                active = sum(track.tracking_status == "active" for track in tracks)
                values = dict(
                    frame_id=frame_id, frame_width=width, frame_height=height, device=device,
                    tracking_fps=fps, processing_ms=elapsed, active_count=active,
                    lost_count=len(tracks) - active, tracks=tracks,
                )
            return TrackingStatus(
                camera_id=CAMERA_ID, tracking_session_id=self._session, state=state, settings=self._settings,
                employee=self._employee, error=self._error, **values,
            )

    def events_since(self, cursor: int) -> tuple[int, tuple[TrackingEvent, ...]]:
        with self._lock:
            return self._event_sequence, tuple(event for seq, event in self._events if seq > cursor)
