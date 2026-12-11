import asyncio
from threading import Event
from time import monotonic, sleep

import cv2
import numpy as np
import pytest

from app.camera import Camera
from app.main import mjpeg
from app.models import CameraConfig


class TestCapture:
    __test__ = False

    def __init__(self, opened=True):
        self.opened = opened
        self.failed = Event()
        self.released = Event()

    def isOpened(self):
        return self.opened

    def read(self):
        sleep(0.03)
        if self.failed.is_set():
            return False, None
        return True, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self):
        self.released.set()


def wait_for(camera, condition, timeout=4):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        status = camera.status()
        if condition(status):
            return status
        sleep(0.01)
    pytest.fail(f"Estado final: {camera.status()}")


def test_dimensions_fps_and_mjpeg_are_derived_from_frames():
    capture = TestCapture()
    camera = Camera(lambda _: capture)
    try:
        assert camera.connect(CameraConfig(kind="usb", source=0)).state == "connecting"
        status = wait_for(camera, lambda state: state.fps is not None)
        assert status.state == "connected"
        assert (status.resolution.width, status.resolution.height) == (64, 48)
        assert 0 < status.fps <= 35
        generation = camera.stream_generation()

        async def sample_stream():
            stream = mjpeg(camera, generation)
            packet = await asyncio.wait_for(anext(stream), timeout=1)
            headers, jpeg = packet.split(b"\r\n\r\n", 1)
            assert headers.startswith(b"--frame\r\nContent-Type: image/jpeg")
            assert headers.endswith(str(len(jpeg) - 2).encode("ascii"))
            decoded = cv2.imdecode(np.frombuffer(jpeg[:-2], dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded.shape == (48, 64, 3)
            stopped = camera.disconnect()
            assert stopped.resolution is None and stopped.fps is None
            with pytest.raises(StopAsyncIteration):
                await anext(stream)

        asyncio.run(sample_stream())
        assert capture.released.wait(1)
    finally:
        camera.close()


def test_retry_failed_open_and_dropped_feed():
    first, second, third = TestCapture(False), TestCapture(), TestCapture()
    attempts = iter([first, second, third])
    camera = Camera(lambda _: next(attempts), retry_delay=0.18)
    try:
        camera.connect(CameraConfig(kind="http", source="http://127.0.0.1:8080/video"))
        failed = wait_for(camera, lambda state: state.state == "reconnecting")
        assert failed.error and failed.resolution is None and failed.fps is None
        assert first.released.wait(1)
        wait_for(camera, lambda state: state.state == "connected")
        second.failed.set()
        dropped = wait_for(camera, lambda state: state.state == "reconnecting")
        assert dropped.error == "Se interrumpió la recepción de video."
        assert camera.frame_after(camera.stream_generation(), 0)[2] is None
        assert second.released.wait(1)
        recovered = wait_for(camera, lambda state: state.state == "connected")
        assert recovered.error is None
    finally:
        camera.close()
    assert third.released.is_set()


def test_changing_source_releases_capture_and_invalidates_old_stream():
    usb, rtsp = TestCapture(), TestCapture()
    camera = Camera(lambda config: usb if config.kind == "usb" else rtsp)
    try:
        config = CameraConfig(kind="usb", source=0)
        camera.connect(config)
        wait_for(camera, lambda state: state.state == "connected")
        generation = camera.stream_generation()
        assert camera.connect(config).state == "connected"
        assert camera.stream_generation() == generation
        camera.connect(CameraConfig(kind="rtsp", source="rtsp://127.0.0.1/live"))
        assert camera.frame_after(generation, 0) == (False, 0, None)
        wait_for(camera, lambda state: state.state == "connected" and state.kind == "rtsp")
        assert usb.released.is_set()
    finally:
        camera.close()
