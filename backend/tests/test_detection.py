from datetime import datetime, timezone
from threading import Event
from time import monotonic, sleep

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.camera import Camera
from app.detection import DetectionService
from app.detection_models import DetectionSettings, PersonDetection
from app.main import create_app
from app.models import CameraConfig


class FakeCapture:
    def __init__(self):
        self.paused = Event()
        self.reads = 0

    def isOpened(self):
        return True

    def read(self):
        sleep(0.015)
        if self.paused.is_set():
            return False, None
        self.reads += 1
        return True, np.zeros((64, 96, 3), dtype=np.uint8)

    def release(self):
        pass


class FakeDetector:
    device = "cpu"

    def __init__(self):
        self.entered = Event()
        self.release = Event()
        self.calls = []

    def predict(self, frame, settings):
        self.calls.append(settings)
        self.entered.set()
        assert self.release.wait(timeout=4)
        sleep(0.003)
        if settings.confidence > 0.8:
            return ()
        return (PersonDetection(
            x1=5, y1=24, x2=40, y2=50, confidence=0.8, detected_at=datetime.now(timezone.utc),
        ),)


def until(get, predicate, timeout=4):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        current = get()
        if predicate(current):
            return current
        sleep(0.015)
    pytest.fail(f"Último estado: {get()}")


def test_inference_does_not_block_capture_and_skips_queued_frames():
    capture = FakeCapture()
    detector = FakeDetector()
    loads = []

    def load():
        loads.append(True)
        return detector

    camera = Camera(lambda _: capture, retry_delay=0.1)
    service = DetectionService(camera, load)
    try:
        assert service.status().state == "disabled"
        assert not loads
        settings = DetectionSettings(enabled=True, image_size=416)
        assert service.configure(settings).state == "waiting_camera"
        camera.connect(CameraConfig(kind="usb", source=0))
        assert detector.entered.wait(2)
        first = camera.latest_frame().sequence
        until(camera.latest_frame, lambda frame: frame.sequence >= first + 5)
        assert len(detector.calls) == 1
        detector.release.set()

        active = until(service.status, lambda value: value.visible_count == 1 and value.frame_id >= first + 5)
        assert active.people[0].detected_at.tzinfo == timezone.utc
        assert active.device == "cpu" and active.processing_ms > 0
        assert detector.calls[0].image_size == 416

        generation = service.stream_generation()
        _, _, jpeg = service.frame_after(generation, 0)
        annotated = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert annotated[30, 5, 1] > 100
        original = camera.latest_frame().image
        assert not original.any()

        updated = DetectionSettings(enabled=True, confidence=0.9)
        service.configure(updated)
        empty = until(service.status, lambda value: value.visible_count == 0)
        assert empty.people == ()
        assert service.frame_after(generation, 0)[0] is False
        assert empty.settings == updated

        capture.paused.set()
        waiting = until(service.status, lambda value: value.state == "waiting_camera")
        assert waiting.visible_count is None and waiting.people == ()
        capture.paused.clear()
        until(service.status, lambda value: value.state == "running")

        assert service.configure(DetectionSettings()).state == "disabled"
        assert service.stream_generation() is None
        assert camera.status().state == "connected"
        service.configure(settings)
        until(service.status, lambda value: value.state == "running")
        assert len(loads) == 1
    finally:
        detector.release.set()
        service.close()
        camera.close()


def test_detection_api_updates_websocket_and_validates_settings():
    camera = Camera()
    with TestClient(create_app(camera)) as api:
        assert api.get("/api/detection/stream").status_code == 409
        assert api.get("/api/detection/status").json()["state"] == "disabled"
        with api.websocket_connect("/api/detection/ws") as ws:
            assert ws.receive_json()["visible_count"] is None
            result = api.put("/api/detection/settings", json={
                "enabled": True, "confidence": 0.56, "image_size": 512,
            })
            assert result.status_code == 200
            event = ws.receive_json()
            assert event == result.json()
            assert event["state"] == "waiting_camera"
            assert event["settings"]["image_size"] == 512
        assert api.put("/api/detection/settings", json={"image_size": 513}).status_code == 422
        assert api.put("/api/detection/settings", json={"confidence": 1.5}).status_code == 422
