from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
import logging
from threading import Condition, Thread
from time import perf_counter

import cv2
import numpy as np

from .camera import Camera
from .detection_models import DetectionSettings, DetectionState, DetectionStatus, PersonDetection
from .detector import DetectorError, PersonDetector, YoloPersonDetector
from .hands.service import HandService
from .tracking import TrackingService
from .tracking_models import BoundingBox, TrackingStatus

logger = logging.getLogger(__name__)


class DetectionService:
    def __init__(
        self, camera: Camera, factory: Callable[[], PersonDetector] = YoloPersonDetector,
        tracking: TrackingService | None = None,
        hands: HandService | None = None,
    ):
        self._camera = camera
        self._factory = factory
        self._detector: PersonDetector | None = None
        self._condition = Condition()
        self._thread: Thread | None = None
        self._closed = False
        self._settings = DetectionSettings()
        self._revision = 0
        self._source_revision: int | None = None
        self._status = DetectionStatus(settings=self._settings, revision=0, state="disabled")
        self._jpeg: bytes | None = None
        self.tracking = tracking if tracking is not None else TrackingService()
        self.hands = hands if hands is not None else HandService(camera)

    def refresh_tracking(self) -> TrackingService:
        with self._condition:
            frame = self._camera.latest_frame()
            self.tracking.invalidate(frame.revision if frame is not None else None)
            self.hands.invalidate()
            return self.tracking

    def configure(self, settings: DetectionSettings) -> DetectionStatus:
        with self._condition:
            if settings != self._settings or self._status.state == "error":
                self._settings = settings
                self.hands.set_person_detection(settings.enabled)
                if not settings.enabled:
                    self.tracking.reset()
                self._revision += 1
                self._source_revision = None
                self._clear("waiting_camera" if settings.enabled else "disabled")
                if self._thread is None and settings.enabled:
                    self._thread = Thread(target=self._run, name="person-detection", daemon=True)
                    self._thread.start()
                self._condition.notify_all()
            return self.status()

    def status(self) -> DetectionStatus:
        with self._condition:
            frame = self._camera.latest_frame()
            if self._settings.enabled and (frame is None or frame.revision != self._source_revision):
                return self._new_status("waiting_camera")
            return self._status

    def stream_generation(self) -> int | None:
        with self._condition:
            return self._revision if self._settings.enabled and self._camera.stream_generation() is not None else None

    def frame_after(self, generation: int, sequence: int) -> tuple[bool, int, bytes | None]:
        with self._condition:
            if generation != self.stream_generation():
                return False, sequence, None
            current = self.status()
            if current.state != "running" or current.frame_id is None or current.frame_id == sequence:
                return True, sequence, None
            return True, current.frame_id, self._jpeg

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=6)
        self.tracking.reset()
        self.hands.close()

    def _new_status(self, state: DetectionState, **values) -> DetectionStatus:
        return DetectionStatus(
            settings=self._settings, revision=self._revision, state=state, **values,
        )

    def _clear(self, state: DetectionState) -> None:
        self._jpeg = None
        self._status = self._new_status(state)

    def _run(self) -> None:
        sequence = 0
        window = deque()
        while True:
            with self._condition:
                if self._closed:
                    return
                if not self._settings.enabled:
                    self._condition.wait()
                    continue
                frame = self._camera.latest_frame()
                revision = self._revision
                settings = self._settings
                if frame is None:
                    self.tracking.invalidate(None)
                    self.hands.invalidate()
                    self._source_revision = None
                    self._clear("waiting_camera")
                    window.clear()
                    self._condition.wait(timeout=0.025)
                    continue
                if frame.revision != self._source_revision:
                    self.tracking.invalidate(frame.revision)
                    self._source_revision = frame.revision
                    self._clear("loading")
                    window.clear()
                if self._status.state == "error":
                    self._condition.wait(timeout=0.1)
                    continue
                if frame.sequence == sequence and self._status.state == "running":
                    self._condition.wait(timeout=0.025)
                    continue

            sequence = frame.sequence
            try:
                if self._detector is None:
                    self._detector = self._factory()
                    # Read the newest frame after model startup.
                    continue
                started = perf_counter()
                floor = self.tracking.inference_confidence
                inference_settings = settings if floor is None else settings.model_copy(
                    update={"confidence": min(floor, settings.confidence)},
                )
                observations = self._detector.predict(frame.image, inference_settings)
                people = tuple(person for person in observations if person.confidence >= settings.confidence)
                detected_at = people[0].detected_at if people else datetime.now(timezone.utc)
                with self._condition:
                    if not self._current(revision, frame.revision):
                        continue
                    try:
                        tracking = self.tracking.process(
                            frame.revision, sequence, frame.image.shape[1], frame.image.shape[0],
                            observations, self._detector.device, started,
                        )
                    except Exception:
                        logger.exception("ByteTrack processing failed")
                        self.tracking.fail()
                        tracking = self.tracking.status()
                    self.hands.publish(frame, tracking, frame.timestamp)
                jpeg = annotate(frame.image, people, tracking)
                completed = perf_counter()
                with self._condition:
                    if not self._current(revision, frame.revision):
                        continue
                    window.append(completed)
                    while len(window) > 2 and completed - window[1] >= 2:
                        window.popleft()
                    elapsed = completed - window[0]
                    self._jpeg = jpeg
                    self._status = self._new_status(
                        "running", device=self._detector.device, frame_id=sequence,
                        detected_at=detected_at, people=people, visible_count=len(people),
                        inference_fps=round((len(window) - 1) / elapsed, 1) if elapsed >= 1 else None,
                        processing_ms=round((completed - started) * 1000, 1),
                    )
            except Exception as error:
                logger.exception("Person detection failed")
                detail = str(error) if isinstance(error, DetectorError) else "No se pudo procesar el video con YOLO."
                with self._condition:
                    if self._current(revision, frame.revision):
                        self.tracking.reset()
                        self.hands.clear()
                        self._jpeg = None
                        self._status = self._new_status("error", error=detail)

    def _current(self, revision: int, source_revision: int) -> bool:
        latest = self._camera.latest_frame()
        return (
            not self._closed and revision == self._revision
            and latest is not None and latest.revision == source_revision
        )


def annotate(frame, people: tuple[PersonDetection, ...], tracking: TrackingStatus | None = None) -> bytes:
    overlay = frame.copy()
    if tracking and tracking.state == "running":
        for track in tracking.tracks:
            if track.tracking_status != "active":
                continue
            color = (95, 235, 65) if track.is_selected_employee else (255, 155, 45)
            if tracking.settings.show_trails:
                for origin, target in zip(track.trajectory, track.trajectory[1:]):
                    if origin is not None and target is not None:
                        cv2.line(overlay, (round(origin.x), round(origin.y)),
                                 (round(target.x), round(target.y)), color, 2, cv2.LINE_AA)
            box = track.bounding_box
            draw_box(overlay, box, f"ID {track.track_id}  {track.confidence:.0%}", color)
    else:
        for person in people:
            draw_box(overlay, person, f"Persona {person.confidence:.0%}", (100, 235, 80))
    ok, jpeg = cv2.imencode(".jpg", overlay)
    if not ok:
        raise DetectorError("No se pudo codificar el video procesado.")
    return jpeg.tobytes()


def draw_box(frame: np.ndarray, box: BoundingBox | PersonDetection, label: str, color: tuple[int, int, int]) -> None:
    cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), color, 2)
    cv2.putText(frame, label, (box.x1, max(15, box.y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
