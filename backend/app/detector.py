from datetime import datetime, timezone
from os import environ
from pathlib import Path
from typing import Protocol

from numpy import ndarray

from .detection_models import DetectionSettings, Device, PersonDetection


class PersonDetector(Protocol):
    device: Device

    def predict(self, frame: ndarray, settings: DetectionSettings) -> tuple[PersonDetection, ...]: ...


class DetectorError(Exception):
    pass


class YoloPersonDetector:
    def __init__(self):
        weights = Path(__file__).resolve().parents[1] / "models" / "yolo11n.pt"
        if not weights.is_file():
            raise DetectorError("Faltan los pesos locales backend/models/yolo11n.pt.")

        environ.setdefault("YOLO_CONFIG_DIR", str(weights.parent / ".ultralytics"))
        environ.setdefault("YOLO_AUTOINSTALL", "false")
        environ.setdefault("YOLO_OFFLINE", "true")
        try:
            import torch
            from ultralytics import YOLO, settings
        except ImportError as error:
            raise DetectorError("Instala las dependencias de requirements-ai.txt.") from error

        settings.update({"sync": False})
        self._model = YOLO(str(weights), task="detect")
        self.device: Device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            # Leave CPU cores available for camera decoding and MediaPipe.
            torch.set_num_threads(min(4, torch.get_num_threads()))

    def predict(self, frame: ndarray, settings: DetectionSettings) -> tuple[PersonDetection, ...]:
        try:
            boxes = self._boxes(frame, settings)
        except (RuntimeError, NotImplementedError):
            if self.device == "cpu":
                raise
            self.device = "cpu"
            # Recreate the predictor when changing devices. The loaded model stays in memory.
            self._model.predictor = None
            self._model.to("cpu")
            boxes = self._boxes(frame, settings)

        when = datetime.now(timezone.utc)
        height, width = frame.shape[:2]
        if boxes is None:
            return ()
        return tuple(
            PersonDetection(
                x1=max(0, round(x1)), y1=max(0, round(y1)),
                x2=min(width - 1, round(x2)), y2=min(height - 1, round(y2)),
                confidence=float(confidence), detected_at=when,
            )
            for x1, y1, x2, y2, confidence, class_id in boxes.data.detach().cpu().tolist()
            if class_id == 0
        )

    def _boxes(self, frame: ndarray, settings: DetectionSettings):
        return self._model.predict(
            frame,
            classes=[0],
            conf=settings.confidence,
            imgsz=settings.image_size,
            device=0 if self.device == "cuda" else "cpu",
            verbose=False,
        )[0].boxes
