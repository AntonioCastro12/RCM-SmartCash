from argparse import Namespace
from collections.abc import Collection
from pathlib import Path
from typing import Protocol

import numpy as np

from .detection_models import PersonDetection
from .tracking_models import TrackerParameters


class PersonTracker(Protocol):
    def update(self, people: tuple[PersonDetection, ...]) -> dict[int, PersonDetection]: ...
    def discard(self, expired: Collection[int]) -> None: ...


class ByteTrack:
    def __init__(self, parameters: TrackerParameters):
        # Load only when tracking starts, after the local-only YOLO adapter is initialized.
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.engine.results import Boxes

        self._tracker = BYTETracker(Namespace(**parameters.model_dump()))
        self._boxes = Boxes

    def update(self, people: tuple[PersonDetection, ...]) -> dict[int, PersonDetection]:
        rows = np.array([
            (person.x1, person.y1, person.x2, person.y2, person.confidence, 0)
            for person in people
        ], dtype=np.float32).reshape(-1, 6)
        width = max((person.x2 for person in people), default=1)
        height = max((person.y2 for person in people), default=1)
        tracks = self._tracker.update(self._boxes(rows, (height, width)))
        return {int(row[4]): people[int(row[7])] for row in tracks}

    def discard(self, expired: Collection[int]) -> None:
        # Expire before association, so a reappearance past the deadline cannot recover the old ID.
        self._tracker.lost_stracks = [
            track for track in self._tracker.lost_stracks if track.track_id not in expired
        ]
        self._tracker.tracked_stracks = [
            track for track in self._tracker.tracked_stracks if track.track_id not in expired
        ]


def read_tracker_parameters() -> TrackerParameters:
    import yaml

    path = Path(__file__).resolve().parents[1] / "config" / "bytetrack.yaml"
    parameters = TrackerParameters.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if parameters.track_low_thresh >= parameters.track_high_thresh:
        raise ValueError("track_low_thresh must be below track_high_thresh")
    return parameters
