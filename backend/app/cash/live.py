from collections import deque
from math import hypot
from threading import Condition, Thread
from time import perf_counter
import logging

import cv2

from ..camera import Camera, CapturedFrame
from ..hands.service import HandService
from .models import CashObject, CashSettings, CashStatus, ReviewRequest
from .recognition import CashRecognitionService, INFO
from .store import DatasetStore

log = logging.getLogger(__name__)
STATUS_EVENT = {
    "CANDIDATE": "cash_candidate_recognized", "RECOGNIZED": "cash_recognized",
    "LOW_CONFIDENCE": "cash_low_confidence", "OCCLUDED": "cash_occluded",
    "UNKNOWN": "cash_unknown", "REVIEW_REQUIRED": "cash_low_confidence",
}


def associate_hand(item: CashObject, hands) -> CashObject:
    box = item.box
    x, y = (box.x1+box.x2)/2, (box.y1+box.y2)/2
    options = []
    for hand in hands:
        h = hand.bounding_box
        size = max(20, h.x2-h.x1, h.y2-h.y1)
        distance = hypot(max(h.x1-x, 0, x-h.x2), max(h.y1-y, 0, y-h.y2)) / size
        if distance <= 0.53:
            options.append((distance, hand))
    options.sort(key=lambda value: value[0])
    if not options:
        return item
    distance, hand = options[0]
    if (hand.association_status != "associated" or hand.person_track_id is None
            or len(options)>1 and options[1][0]-distance < 0.22):
        return item.model_copy(update={"association": "uncertain"})
    return item.model_copy(update={
        "association": "nearby", "person_track_id": hand.person_track_id,
        "hand_track_id": hand.hand_track_id, "tracking_session_id": hand.tracking_session_id,
    })


def regions(frame: CapturedFrame, hands, scope):
    height, width = frame.image.shape[:2]
    full = (0, 0, width, height)
    active = sorted(hands, key=lambda hand: not hand.is_employee)
    scopes = []
    if scope != "full":
        for hand in active[:2]:
            box = hand.bounding_box
            pad = int(max(box.x2-box.x1, box.y2-box.y1) * 0.75)
            candidate = (max(0, box.x1-pad), max(0, box.y1-pad), min(width, box.x2+pad), min(height, box.y2+pad))
            if candidate not in scopes and candidate != full:
                scopes.append(candidate)
    if scope != "hands" or not scopes:
        scopes.append(full)
    return scopes


class LiveCash:
    def __init__(self, camera: Camera, hands: HandService, store: DatasetStore, active_learning=None):
        self.camera, self.hands, self.store = camera, hands, store
        self.engine = CashRecognitionService(store)
        self.active_learning = active_learning
        self._condition = Condition()
        self._settings = CashSettings()
        self._status = CashStatus(settings=self._settings, state="disabled", ocr_available=self.engine.ocr.available)
        self._thread = None
        self._generation = 0
        self._closed = False
        self._recent: deque[tuple[CapturedFrame, CashStatus]] = deque(maxlen=2)
        self._jpeg: bytes | None = None

    def configure(self, settings: CashSettings) -> CashStatus:
        with self._condition:
            if settings != self._settings or self._status.state == "error":
                self._settings = settings
                self._clear()
            if settings.enabled and self._thread is None:
                self._thread = Thread(target=self._run, name="cash-recognition", daemon=True)
                self._thread.start()
            self._condition.notify_all()
            return self._status

    def _clear(self) -> None:
        self._generation += 1
        self._recent.clear()
        self._jpeg = None
        self.engine.reset_tracks()
        self._status = CashStatus(
            settings=self._settings, state="waiting_video" if self._settings.enabled else "disabled",
            ocr_available=self.engine.ocr.available,
            model_id=self.engine.model_id,
            model_version=self.engine.model_version,
        )

    def status(self) -> CashStatus:
        with self._condition:
            latest = self.camera.latest_frame()
            if self._recent and (latest is None or latest.revision != self._recent[-1][0].revision):
                self._clear()
            return self._status

    def stream_generation(self):
        with self._condition:
            return self._generation if self.status().state == "running" else None

    def frame_after(self, generation: int, sequence: int):
        with self._condition:
            if generation != self.stream_generation():
                return False, sequence, None
            frame_id = self._status.frame_id
            return (True, frame_id, self._jpeg) if frame_id is not None and frame_id != sequence else (True, sequence, None)

    def review(self, request: ReviewRequest):
        with self._condition:
            self.status()
            pair = next((pair for pair in self._recent if pair[0].sequence == request.frame_id), None)
        if pair is None:
            return None
        frame, _ = pair
        sample = self.store.add(frame.image, f"cash-{frame.sequence}.png", request,
                                request.annotations, frame.sequence, frame.timestamp)
        return sample

    def freeze(self):
        with self._condition:
            self.status()
            return self._recent[-1] if self._recent else None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._thread is None or not self._thread.is_alive():
            self.engine.ocr.close()

    def _run(self) -> None:
        sequence = 0
        previous_generation = -1
        last = 0.0
        last_event = 0.0
        frames: deque[float] = deque(maxlen=30)
        while True:
            with self._condition:
                if self._closed:
                    return
                state = self.status().state
                if not self._settings.enabled or state == "error":
                    self._condition.wait(timeout=0.3)
                    continue
                settings, generation = self._settings, self._generation
                delay = 1/settings.target_fps - (perf_counter()-last)
                if delay > 0:
                    self._condition.wait(timeout=delay)
                    continue
            raw = self.camera.latest_frame()
            if raw is None:
                with self._condition:
                    self._condition.wait(timeout=0.05)
                continue
            snapshot = self.hands.sample() if settings.scope != "full" else None
            hands = ()
            frame = raw
            if snapshot:
                paired, hand_status = snapshot
                if (paired.frame.revision == raw.revision and paired.frame.sequence > sequence
                        and 0 <= (raw.timestamp-paired.frame.timestamp).total_seconds() <= 0.40):
                    frame = paired.frame
                    hands = tuple(hand for hand in hand_status.hands if hand.tracking_status == "active")
            if frame.sequence == sequence:
                with self._condition:
                    self._condition.wait(timeout=0.04)
                continue
            if generation != previous_generation:
                previous_generation = generation
                frames.clear()
            last = perf_counter()
            sequence = frame.sequence
            try:
                objects = tuple(associate_hand(item, hands) for item in self.engine.recognize(
                    frame.image, regions(frame, hands, settings.scope), settings.ocr_enabled,
                    tiled_inference=settings.tiled_inference,
                    inference_imgsz=settings.inference_imgsz,
                ))
                if settings.active_learning_capture and self.active_learning is not None and objects:
                    reasons = self.active_learning.detect_reasons(frame.image, objects)
                    if reasons:
                        self.active_learning.enqueue_candidate(
                            frame.image, objects, reasons, frame_id=sequence, model_version=self.engine.model_version
                        )
                elapsed = (perf_counter()-last)*1000
                annotated = render(frame, objects)
                completed = perf_counter()
                frames.append(completed)
                while len(frames)>2 and completed-frames[1]>2:
                    frames.popleft()
                span = completed-frames[0]
                fps = round((len(frames)-1)/span, 1) if span >= 1 else None
                with self._condition:
                    latest = self.camera.latest_frame()
                    if generation != self._generation or latest is None or latest.revision != frame.revision:
                        continue
                    self._status = CashStatus(
                        settings=settings, state="running", frame_id=sequence, timestamp=frame.timestamp,
                        objects=objects, processing_ms=round(elapsed, 1), fps=fps,
                        references=self.engine.reference_count,
                        model_id=self.engine.model_id,
                        model_version=self.engine.model_version,
                        ocr_available=self.engine.ocr.available, error=self.engine.model_error,
                    )
                    self._jpeg = annotated
                    self._recent.append((frame, self._status))
                    if completed-last_event >= 1:
                        for item in objects:
                            fields = item.model_dump(mode="json")
                            self.store.events.emit("cash_detected", frame_id=sequence, **fields)
                            self.store.events.emit(STATUS_EVENT[item.state], frame_id=sequence, **fields)
                            if item.association == "uncertain":
                                self.store.events.emit("cash_association_uncertain", frame_id=sequence, **fields)
                        last_event = completed
            except Exception:
                log.exception("Cash inference failed")
                with self._condition:
                    if generation == self._generation:
                        self._clear()
                        self._status = CashStatus(settings=settings, state="error", error="Falló el reconocimiento de efectivo.")


def render(frame, objects) -> bytes:
    image = frame.image.copy()
    for item in objects:
        box = item.box
        color = (75, 220, 135) if item.state == "RECOGNIZED" else (50, 185, 255)
        label = INFO[item.class_id]["name"] if item.class_id else "Por revisar"
        cv2.rectangle(image, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), color, 2)
        cv2.putText(image, label, (int(box.x1), max(14, int(box.y1)-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 2, cv2.LINE_AA)
    factor = min(1, 960/max(image.shape[:2]))
    if factor < 1:
        image = cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("No se pudo codificar efectivo.")
    return jpeg.tobytes()
