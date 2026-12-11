from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from threading import Condition, Thread
from time import perf_counter
from uuid import uuid4

import cv2
from numpy import ndarray

from ..camera import Camera, CapturedFrame
from ..tracking import CAMERA_ID
from ..tracking_models import TrackingSettings, TrackingStatus
from .detector import CONNECTIONS, HandDetector, MediaPipeDetector
from .interactions import InteractionEngine
from .models import Hand, HandEvent, HandEventType, HandSettings, HandStatus, Interaction
from .temporal import HandTracker

logger = logging.getLogger(__name__)
UNASSOCIATED = TrackingStatus(
    camera_id=CAMERA_ID, tracking_session_id=None, settings=TrackingSettings(), state="disabled",
)


@dataclass(frozen=True)
class InputFrame:
    frame: CapturedFrame
    tracks: TrackingStatus
    timestamp: datetime
    camera_kind: str | None


class HandService:
    def __init__(self, camera: Camera, factory: Callable[[], HandDetector] = MediaPipeDetector):
        self._camera = camera
        self._factory = factory
        self._guard = Condition()
        self._closed = False
        self._thread: Thread | None = None
        self._generation = 0
        self._settings = HandSettings()
        self._settings_revision = 0
        self._person_detection = False
        self._tracker = HandTracker()
        self._interactions = InteractionEngine()
        self._status = HandStatus(settings=self._settings, state="disabled")
        self._source: tuple[int, str | None] | None = None
        self._input: InputFrame | None = None
        self._sample: InputFrame | None = None
        self._jpeg: bytes | None = None
        self._events: deque[tuple[int, HandEvent]] = deque(maxlen=80)
        self._event_counter = 0

    def configure(self, settings: HandSettings) -> HandStatus:
        with self._guard:
            old = self._settings
            self._settings = settings
            if old != settings:
                self._settings_revision += 1
            if old.enabled != settings.enabled or old.rotation != settings.rotation or old.mirrored != settings.mirrored:
                self._clear()
            if self._status.state == "error":
                self._clear()
            self._status = self._status.model_copy(update={
                "settings": settings, "settings_revision": self._settings_revision,
            })
            if self._thread is None and settings.enabled:
                self._thread = Thread(target=self._run, name="hands", daemon=True)
                self._thread.start()
            self._guard.notify_all()
            return self._status

    def publish(self, frame: CapturedFrame, tracks: TrackingStatus, timestamp: datetime) -> None:
        with self._guard:
            if not self._settings.enabled:
                return
            self._input = self._accept_frame(frame, tracks, timestamp)
            self._guard.notify_all()

    def set_person_detection(self, enabled: bool) -> None:
        with self._guard:
            if self._person_detection != enabled:
                self._person_detection = enabled
                self._clear()
                self._guard.notify_all()

    def _accept_frame(self, frame: CapturedFrame, tracks: TrackingStatus, stamp: datetime) -> InputFrame:
        source = frame.revision, tracks.tracking_session_id
        if source != self._source:
            self._clear()
            self._source = source
        return InputFrame(frame, tracks, stamp, self._camera.status().kind)

    def _latest_input(self) -> InputFrame | None:
        if self._person_detection:
            return self._input
        frame = self._camera.latest_frame()
        if frame is None:
            self.invalidate()
            return None
        return self._accept_frame(frame, UNASSOCIATED, frame.timestamp)

    def invalidate(self) -> None:
        with self._guard:
            frame = self._camera.latest_frame()
            if self._source is not None and (frame is None or frame.revision != self._source[0]):
                self._clear()
                self._guard.notify_all()

    def clear(self) -> None:
        with self._guard:
            self._clear()
            self._guard.notify_all()

    def _clear(self) -> None:
        stamp = datetime.now(timezone.utc)
        frame_id = self._status.frame_id
        hands_ended = self._tracker.end()
        interactions_ended = self._interactions.end(stamp)
        if frame_id is not None:
            for kind, hand in hands_ended:
                self._emit(frame_id, stamp, kind, hand=hand)
            for kind, interaction in interactions_ended:
                self._emit(frame_id, stamp, kind, interaction=interaction)
        self._generation += 1
        self._source = None
        self._input = self._sample = None
        self._jpeg = None
        self._status = HandStatus(
            settings=self._settings, settings_revision=self._settings_revision,
            state="waiting_video" if self._settings.enabled else "disabled",
        )

    def status(self) -> HandStatus:
        with self._guard:
            self.invalidate()
            return self._status

    def updates(self, cursor: int):
        with self._guard:
            return self.status(), self._event_counter, tuple(event for seq, event in self._events if seq > cursor)

    def sample(self) -> tuple[InputFrame, HandStatus] | None:
        with self._guard:
            status = self.status()
            if self._sample is None or not any(hand.tracking_status == "active" for hand in status.hands):
                return None
            return self._sample, status

    def stream_generation(self) -> int | None:
        with self._guard:
            return self._generation if self.status().state == "running" else None

    def frame_after(self, generation: int, sequence: int) -> tuple[bool, int, bytes | None]:
        with self._guard:
            if generation != self.stream_generation():
                return False, sequence, None
            current = self._status.frame_id
            if current is None or current == sequence:
                return True, sequence, None
            return True, current, self._jpeg

    def close(self) -> None:
        with self._guard:
            self._closed = True
            self._guard.notify_all()
        if self._thread:
            self._thread.join(timeout=6)

    def _run(self) -> None:
        engine = None
        last_frame = 0
        last_start = 0.0
        previous_generation = -1
        times: deque[float] = deque(maxlen=60)
        try:
            while True:
                with self._guard:
                    if self._closed:
                        return
                    if not self._settings.enabled:
                        if engine is not None:
                            engine.close()
                            engine = None
                        self._guard.wait()
                        continue
                    pending = self._latest_input()
                    settings = self._settings
                    settings_revision = self._settings_revision
                    generation = self._generation
                    if pending is None or pending.frame.sequence == last_frame or self._status.state == "error":
                        self._guard.wait(timeout=0.04)
                        continue
                    remaining = 1 / settings.target_fps - (perf_counter() - last_start)
                    if remaining > 0:
                        self._guard.wait(timeout=remaining)
                        continue
                    source_changed = generation != previous_generation
                    if source_changed:
                        times.clear()
                        previous_generation = generation
                    last_frame = pending.frame.sequence

                try:
                    if engine is None:
                        engine = self._factory()
                    elif source_changed:
                        engine.close()
                    last_start = perf_counter()
                    observations = engine.detect(pending.frame.image, pending.tracks, settings)
                    completed = perf_counter()
                    with self._guard:
                        self.invalidate()
                        if generation != self._generation or settings_revision != self._settings_revision:
                            continue
                        hands, changes = self._tracker.update(
                            observations, pending.tracks.tracks, completed, settings.recovery_seconds,
                            pending.tracks.camera_id, pending.tracks.tracking_session_id,
                        )
                        interactions, interactions_changed = self._interactions.update(
                            hands, pending.tracks.tracks, completed, pending.timestamp,
                        )
                        hands = show_interaction_motion(hands, interactions)
                        previous_gestures = {hand.hand_track_id: hand.gesture for hand in self._status.hands}
                        changes = [(kind, hand) for kind, hand in changes if kind != "hand_gesture_changed"]
                        changes.extend(("hand_gesture_changed", hand) for hand in hands
                                       if hand.tracking_status == "active"
                                       and previous_gestures.get(hand.hand_track_id, "UNKNOWN") != hand.gesture)
                        times.append(completed)
                        while len(times) > 2 and completed - times[1] >= 2:
                            times.popleft()
                        elapsed = completed - times[0]
                        status = HandStatus(
                            settings=settings, settings_revision=settings_revision,
                            state="running", frame_id=last_frame, timestamp=pending.timestamp,
                            camera_id=pending.tracks.camera_id, tracking_session_id=pending.tracks.tracking_session_id,
                            hands=hands, interactions=interactions, inference_ms=round((completed - last_start) * 1000, 1),
                            fps=round((len(times) - 1) / elapsed, 1) if elapsed >= 1 else None, device="cpu",
                        )
                    jpeg = paint(pending, status)
                    with self._guard:
                        self.invalidate()
                        if generation == self._generation and settings_revision == self._settings_revision:
                            self._status, self._sample, self._jpeg = status, pending, jpeg
                            for kind, hand in changes:
                                self._emit(last_frame, pending.timestamp, kind, hand=hand)
                            for kind, interaction in interactions_changed:
                                self._emit(last_frame, pending.timestamp, kind, interaction=interaction)
                except Exception as error:
                    logger.exception("Hand processing failed")
                    with self._guard:
                        if generation == self._generation:
                            self._status = HandStatus(
                                settings=self._settings, settings_revision=self._settings_revision,
                                state="error", error=str(error)
                                if isinstance(error, FileNotFoundError) else "No se pudo ejecutar MediaPipe.",
                            )
                            self._sample = self._jpeg = None
        finally:
            if engine is not None:
                engine.close()

    def _emit(self, frame_id: int, timestamp: datetime, kind: HandEventType,
              hand: Hand | None = None, interaction: Interaction | None = None) -> None:
        fields = hand.model_dump(include=set(HandEvent.model_fields)) if hand else {}
        if interaction:
            fields.update(camera_id=self._status.camera_id, tracking_session_id=interaction.tracking_session_id,
                          person_track_id=interaction.employee_track_id, hand_track_id=interaction.employee_hand_id)
        if kind == "hand_tracking_updated":
            fields.pop("landmarks", None)
        self._event_counter += 1
        self._events.append((self._event_counter, HandEvent(
            **fields, interaction=interaction, event_id=str(uuid4()), event_type=kind, timestamp=timestamp,
            frame_id=frame_id,
        )))


def show_interaction_motion(hands: tuple[Hand, ...], interactions: tuple[Interaction, ...]) -> tuple[Hand, ...]:
    motion = {}
    for pair in interactions:
        if pair.state in ("APPROACHING", "SEPARATING"):
            gesture = "HAND_APPROACH" if pair.state == "APPROACHING" else "HAND_SEPARATION"
            motion.update({pair.employee_hand_id: gesture, pair.other_hand_id: gesture})
    return tuple(
        hand.model_copy(update={"gesture": motion[hand.hand_track_id], "gesture_confidence": 0.55})
        if hand.tracking_status == "active" and hand.hand_track_id in motion else hand for hand in hands
    )


def paint(pending: InputFrame, status: HandStatus) -> bytes:
    frame: ndarray = pending.frame.image.copy()
    for track in pending.tracks.tracks:
        if track.tracking_status == "active":
            box = track.bounding_box
            color = (95, 235, 65) if track.is_selected_employee else (255, 155, 45)
            cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), color, 1)
    for hand in status.hands:
        if hand.tracking_status != "active":
            continue
        color = (100, 235, 80) if hand.is_employee else (245, 155, 45)
        if hand.association_status == "uncertain":
            color = (45, 185, 255)
        box = hand.bounding_box
        cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), color, 2)
        owner = f" / P{hand.person_track_id}" if hand.person_track_id else " / ?"
        cv2.putText(frame, f"M{hand.hand_track_id}{owner}", (box.x1, max(13, box.y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        if status.settings.show_landmarks:
            points = [(round(point.x), round(point.y)) for point in hand.landmarks]
            for start, end in CONNECTIONS:
                cv2.line(frame, points[start], points[end], color, 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(frame, point, 2, (235, 235, 235), -1, cv2.LINE_AA)
        if status.settings.show_trails:
            for start, end in zip(hand.trajectory, hand.trajectory[1:]):
                if start is not None and end is not None:
                    cv2.line(frame, (round(start.x), round(start.y)), (round(end.x), round(end.y)),
                             color, 1, cv2.LINE_AA)
    largest = max(frame.shape[:2])
    if largest > 960:
        ratio = 960 / largest
        frame = cv2.resize(frame, (round(frame.shape[1] * ratio), round(frame.shape[0] * ratio)),
                           interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise OSError("No se pudo codificar la vista de manos.")
    return jpeg.tobytes()
