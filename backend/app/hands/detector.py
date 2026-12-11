from collections.abc import Sequence
from math import hypot
from pathlib import Path
from time import perf_counter
from typing import Protocol

import cv2
from numpy import ndarray

from ..tracking_models import BoundingBox, Position, TrackingStatus
from .models import HandSettings, Landmark, Observation

Region = tuple[int, int, int, int]

CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


class HandDetector(Protocol):
    def detect(self, frame: ndarray, tracks: TrackingStatus, settings: HandSettings) -> tuple[Observation, ...]: ...
    def close(self) -> None: ...


def regions(shape: Sequence[int], tracks: TrackingStatus) -> list[Region]:
    height, width = shape[:2]
    active = [track for track in tracks.tracks if track.tracking_status == "active"]
    employee = next((track for track in active if track.is_selected_employee), None)
    if employee:
        center = employee.center_position
        body = employee.bounding_box
        active = sorted(active, key=lambda track: (
            not track.is_selected_employee,
            hypot(track.center_position.x - center.x, track.center_position.y - center.y),
        ))
        active = [track for track in active if hypot(
            track.center_position.x - center.x, track.center_position.y - center.y,
        ) <= max(body.y2 - body.y1, track.bounding_box.y2 - track.bounding_box.y1) * 1.35]
    output = []
    for track in active[:2]:
        box = track.bounding_box
        body_height = box.y2 - box.y1
        padding = round(max(box.x2 - box.x1, body_height * 0.55) * 0.55)
        output.append((max(0, box.x1 - padding), max(0, box.y1 - padding),
                       min(width, box.x2 + padding), min(height, box.y2 + padding)))
    return output


def project(points, region: Region, rotation: int, mirrored: bool) -> tuple[Landmark, ...]:
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    output = []
    for x, y, z in points:
        if mirrored:
            x = 1 - x
        if rotation == 90:
            x, y = y, 1 - x
        elif rotation == 180:
            x, y = 1 - x, 1 - y
        elif rotation == 270:
            x, y = 1 - y, x
        output.append(Landmark(
            x=round(min(right - 1, max(left, left + x * width)), 2),
            y=round(min(bottom - 1, max(top, top + y * height)), 2),
            z=round(z * (height if rotation in (90, 270) else width), 2),
        ))
    return tuple(output)


def observation(points: tuple[Landmark, ...], handedness, score: float | None) -> Observation:
    box = BoundingBox(
        x1=round(min(point.x for point in points)), y1=round(min(point.y for point in points)),
        x2=round(max(point.x for point in points)), y2=round(max(point.y for point in points)),
    )
    return Observation(
        landmarks=points, bounding_box=box, handedness=handedness, handedness_confidence=score,
        center_position=Position(x=(box.x1 + box.x2) / 2, y=(box.y1 + box.y2) / 2),
    )


def scale(hand: Observation) -> float:
    return max(8, hypot(hand.landmarks[0].x - hand.landmarks[9].x,
                        hand.landmarks[0].y - hand.landmarks[9].y))


class MediaPipeDetector:
    def __init__(self):
        self._model = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"
        self._engines = {}
        self._thresholds: tuple[float, float] | None = None
        self._last_full_ms = -1

    def detect(self, frame: ndarray, tracks: TrackingStatus, settings: HandSettings) -> tuple[Observation, ...]:
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks.python import BaseOptions, vision

        if not self._model.is_file():
            raise FileNotFoundError("Falta backend/models/hand_landmarker.task.")
        thresholds = settings.detection_threshold, settings.presence_threshold
        if thresholds != self._thresholds:
            self.close()
            self._thresholds = thresholds

        height, width = frame.shape[:2]
        full = (0, 0, width, height)
        windows = regions(frame.shape, tracks) if settings.strategy != "full" else []
        if not windows or settings.strategy == "hybrid" and full not in windows:
            windows.append(full)
        hands: list[Observation] = []
        for region in windows:
            if region == full and settings.strategy == "hybrid" and len(hands) >= 2:
                break
            left, top, right, bottom = region
            if right - left < 16 or bottom - top < 16:
                continue
            crop = frame[top:bottom, left:right]
            full_frame = region == full
            longest_edge = max(crop.shape[:2])
            size_limit = 960 if full_frame else 640
            if longest_edge > size_limit:
                factor = size_limit / longest_edge
                crop = cv2.resize(crop, (round(crop.shape[1] * factor), round(crop.shape[0] * factor)),
                                  interpolation=cv2.INTER_AREA)
            if settings.rotation:
                crop = cv2.rotate(crop, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                         270: cv2.ROTATE_90_COUNTERCLOCKWISE}[settings.rotation])
            if settings.mirrored:
                crop = cv2.flip(crop, 1)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            picture = Image(image_format=ImageFormat.SRGB, data=rgb)
            hand_limit = 2 if full_frame and not tracks.settings.enabled and settings.strategy == "hybrid" else 6
            key = full_frame, hand_limit
            if key not in self._engines:
                self._engines[key] = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(self._model), delegate=BaseOptions.Delegate.CPU),
                    running_mode=vision.RunningMode.VIDEO if full_frame else vision.RunningMode.IMAGE,
                    num_hands=hand_limit, min_hand_detection_confidence=thresholds[0],
                    min_hand_presence_confidence=thresholds[1],
                ))
            engine = self._engines[key]
            if full_frame:
                self._last_full_ms = max(int(perf_counter() * 1000), self._last_full_ms + 1)
                result = engine.detect_for_video(picture, self._last_full_ms)
            else:
                result = engine.detect(picture)
            for index, points in enumerate(result.hand_landmarks):
                category = next(iter(result.handedness[index]), None) if index < len(result.handedness) else None
                side = category.category_name.lower() if category and category.score >= settings.handedness_threshold else "unknown"
                hand = observation(project(((p.x, p.y, p.z) for p in points), region, settings.rotation,
                                           settings.mirrored), side if side in ("left", "right") else "unknown",
                                   category.score if category else None)
                if not any(hypot(hand.center_position.x - other.center_position.x,
                                 hand.center_position.y - other.center_position.y) < min(scale(hand), scale(other)) * 0.55
                           for other in hands):
                    hands.append(hand)
        return tuple(hands[:10])

    def close(self) -> None:
        for engine in self._engines.values():
            engine.close()
        self._engines.clear()
        self._last_full_ms = -1
