from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Condition, Thread
from time import monotonic
from typing import Protocol

import cv2
from numpy import ndarray

from .models import CameraConfig, CameraStatus, Resolution


class Capture(Protocol):
    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, ndarray | None]: ...
    def release(self) -> None: ...


class FrameProcessor(Protocol):
    def __call__(self, frame: ndarray, /) -> ndarray: ...


class CaptureError(Exception):
    pass


@dataclass(frozen=True)
class CapturedFrame:
    sequence: int
    revision: int
    image: ndarray
    timestamp: datetime


def open_capture(config: CameraConfig) -> Capture:
    if isinstance(config.source, int):
        return cv2.VideoCapture(config.source)
    return cv2.VideoCapture(config.source, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
    ])


class Camera:
    def __init__(
        self,
        capture_factory: Callable[[CameraConfig], Capture] = open_capture,
        processor: FrameProcessor | None = None,
        retry_delay: float = 2,
    ):
        self._open_capture = capture_factory
        self._processor = processor
        self._retry_delay = retry_delay
        self._condition = Condition()
        self._thread: Thread | None = None
        self._closed = False
        self._generation = 0
        self._config: CameraConfig | None = None
        self._status = CameraStatus(state="disconnected")
        self._sequence = 0
        self._frame: bytes | None = None
        self._revision = 0
        self._latest: CapturedFrame | None = None

    def latest_frame(self) -> CapturedFrame | None:
        """Return the shared frame. Consumers must copy it before annotating."""
        with self._condition:
            return self._latest

    def _clear_frame(self) -> None:
        self._frame = None
        self._latest = None
        self._revision += 1

    def connect(self, config: CameraConfig) -> CameraStatus:
        with self._condition:
            if self._config == config:
                return self._status
            self._generation += 1
            self._config = config
            self._clear_frame()
            self._status = CameraStatus(state="connecting", kind=config.kind)
            if self._thread is None:
                self._thread = Thread(target=self._run, name="camera-capture", daemon=True)
                self._thread.start()
            self._condition.notify_all()
            return self._status

    def disconnect(self) -> CameraStatus:
        with self._condition:
            self._generation += 1
            self._config = None
            self._clear_frame()
            self._status = CameraStatus(state="disconnected")
            self._condition.notify_all()
            return self._status

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self.disconnect()
        if self._thread is not None:
            self._thread.join(timeout=6)

    def status(self) -> CameraStatus:
        with self._condition:
            return self._status

    def stream_generation(self) -> int | None:
        with self._condition:
            return self._generation if self._config is not None else None

    def frame_after(self, generation: int, sequence: int) -> tuple[bool, int, bytes | None]:
        with self._condition:
            if generation != self._generation:
                return False, sequence, None
            if self._frame is None or self._sequence == sequence:
                return True, sequence, None
            return True, self._sequence, self._frame

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._config is not None)
                if self._closed:
                    return
                config = self._config
                generation = self._generation
            assert config is not None
            try:
                self._capture(config, generation)
            except Exception as error:
                # Avoid exposing source URLs or credentials from OpenCV errors.
                message = str(error) if isinstance(error, CaptureError) else "Error al procesar el video."
                with self._condition:
                    if generation != self._generation:
                        continue
                    self._clear_frame()
                    self._status = CameraStatus(state="reconnecting", kind=config.kind, error=message)
                    self._condition.wait_for(
                        lambda: generation != self._generation,
                        timeout=self._retry_delay,
                    )

    def _capture(self, config: CameraConfig, generation: int) -> None:
        capture = self._open_capture(config)
        timestamps: deque[float] = deque()
        try:
            if not capture.isOpened():
                raise CaptureError("No se pudo abrir la cámara.")
            while True:
                with self._condition:
                    if generation != self._generation:
                        return
                ok, frame = capture.read()
                if not ok or frame is None or not frame.size:
                    raise CaptureError("Se interrumpió la recepción de video.")
                timestamp = datetime.now(timezone.utc)
                now = monotonic()
                timestamps.append(now)
                while len(timestamps) > 2 and now - timestamps[1] >= 2:
                    timestamps.popleft()
                elapsed = now - timestamps[0]
                fps = round((len(timestamps) - 1) / elapsed, 1) if elapsed >= 1 else None
                height, width = frame.shape[:2]
                preview = self._processor(frame) if self._processor is not None else frame
                encoded, jpeg = cv2.imencode(".jpg", preview)
                if not encoded:
                    raise CaptureError("No se pudo codificar el fotograma.")
                with self._condition:
                    if generation != self._generation:
                        return
                    self._sequence += 1
                    self._frame = jpeg.tobytes()
                    if self._processor is None:
                        frame.setflags(write=False)
                    self._latest = CapturedFrame(self._sequence, self._revision, frame, timestamp)
                    self._status = CameraStatus(
                        state="connected", kind=config.kind,
                        resolution=Resolution(width=width, height=height), fps=fps,
                    )
        finally:
            capture.release()
