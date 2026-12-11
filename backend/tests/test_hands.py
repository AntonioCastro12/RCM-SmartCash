from datetime import datetime, timezone
import json

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.camera import Camera
from app.detection import DetectionService
from app.hands import api as hand_api
from app.hands.association import associate
from app.hands.detector import observation, project, regions
from app.hands.gestures import GestureHistory, classify
from app.hands.interactions import InteractionEngine
from app.hands.models import Hand, Landmark
from app.hands.service import HandService
from app.hands.temporal import HandTracker
from app.main import create_app
from app.tracking_models import BoundingBox, Position, Track, TrackingSettings, TrackingStatus
from test_detection import FakeCapture, until
from test_tracking import FakeModel


def palm(x=20, y=25, stance="open"):
    coords = [(0, 16), (-4, 12), (-10, 5), (-15, 0), (-20, 0)]
    for dx in (-9, -3, 3, 8):
        coords.extend(((dx, 0), (dx, -7), (dx, -14), (dx, -21)))
    if stance == "pinch":
        coords[4] = coords[8]
    if stance == "closed":
        for tip in (8, 12, 16, 20):
            coords[tip] = (coords[tip][0], 8)
    return observation(tuple(Landmark(x=x+dx, y=y+dy, z=0) for dx, dy in coords), "right", 0.9)


def person(track_id, x1, x2, employee=False):
    now = datetime.now(timezone.utc)
    return Track(
        camera_id="camera-1", tracking_session_id="session", track_id=track_id, tracking_status="active",
        first_detected_at=now, last_detected_at=now, bounding_box=BoundingBox(x1=x1, x2=x2, y1=2, y2=100),
        center_position=Position(x=(x1+x2)/2, y=51), confidence=0.9, visible_seconds=1,
        is_selected_employee=employee, trajectory=(),
    )


def test_roi_extends_and_maps_rotated_mirrored_coordinates():
    selected = person(1, 30, 60, True)
    tracks = TrackingStatus(camera_id="camera-1", tracking_session_id="session",
                            settings=TrackingSettings(enabled=True), state="running", tracks=(selected,))
    rect, = regions((140, 140, 3), tracks)
    assert rect[0] < 30 and rect[2] > 60 and rect[3] > 100
    assert project([(0.2, 0.3, 0.1)], (20, 30, 120, 80), 90, True)[0].model_dump() == {
        "x": 50.0, "y": 40.0, "z": 5.0,
    }
    assert project([(0.2, 0.4, 0.1)], (20, 30, 120, 80), 270, False)[0].model_dump() == {
        "x": 80.0, "y": 40.0, "z": 5.0,
    }


def test_association_outside_box_overlap_and_no_automatic_reassignment():
    first = person(1, 30, 60, True)
    second = person(2, 100, 130)
    assert associate(palm(70, 45), (first, second), None)[:2] == (1, "associated")
    overlap = person(3, 30, 60)
    assert associate(palm(48, 45), (first, overlap), None)[:2] == (None, "uncertain")
    assert associate(palm(110, 45), (second,), 1)[:2] == (None, "uncertain")


def test_temporal_tracks_survive_occlusion_and_expire():
    service = HandTracker()
    people = (person(1, 30, 60), person(2, 90, 125))

    def step(now, *hands):
        return service.update(hands, people, now, 0.75, "camera-1", "session")

    first, _ = step(0, palm(40, 44), palm(109, 42))
    second, _ = step(0.18, palm(47, 42), palm(105, 42))
    assert len({hand.hand_track_id for hand in first}) == 2
    assert [(h.hand_track_id, h.person_track_id) for h in second] == [(1, 1), (2, 2)]
    assert second[0].velocity_px_s > 0
    _, lost = step(0.3, palm(103, 42))
    assert ("hand_tracking_lost", 1) in [(kind, h.hand_track_id) for kind, h in lost]
    third, recovered = step(0.45, palm(48, 42), palm(102, 42))
    assert third[0].hand_track_id == 1 and None in third[0].trajectory
    assert any(kind == "hand_tracking_recovered" for kind, _ in recovered)
    fourth, ended = step(1.4, palm(50, 42))
    assert fourth[0].hand_track_id == 3
    assert len([kind for kind, _ in ended if kind == "hand_tracking_ended"]) == 2


def test_gestures_and_hysteresis():
    assert classify(palm())[0] == "OPEN_HAND"
    assert classify(palm(stance="pinch"))[0] == "PINCH"
    assert classify(palm(stance="closed"))[0] == "CLOSED_HAND"
    clock = GestureHistory()
    assert clock.update(palm(), 1)[0] == "UNKNOWN"
    assert clock.update(palm(), 1.2)[0] == "OPEN_HAND"
    closed = palm(stance="closed")
    assert clock.update(closed, 1.3)[0] == "OPEN_HAND"
    assert clock.update(closed, 1.5)[0] == "GRASP_CANDIDATE"
    clock.update(palm(), 1.7)
    assert clock.update(palm(), 1.9)[0] == "RELEASE_CANDIDATE"


def test_interactions_advance_and_uncertainty_is_reported():
    engine = InteractionEngine()
    stamp = datetime.now(timezone.utc)
    people = (person(1, 15, 55, True), person(2, 55, 100))

    def step(now, gap, include_other=True):
        first = Hand(**palm(35).model_dump(), person_track_id=1, camera_id="camera-1",
                     tracking_session_id="session", hand_track_id=1, is_employee=True)
        second = Hand(**palm(35+gap).model_dump(), person_track_id=2, camera_id="camera-1",
                      tracking_session_id="session", hand_track_id=2)
        return engine.update((first, second) if include_other else (first,), people, now, stamp)

    assert not step(0, 42)[0]
    assert step(0.2, 27)[0][0].state == "APPROACHING"
    assert step(0.4, 15)[0][0].state == "PROXIMITY"
    assert step(0.63, 25)[0][0].state == "SEPARATING"
    assert step(0.85, 36)[0][0].state == "INTERACTION_COMPLETED"
    assert step(1.05, 22)[0][0].state == "APPROACHING"
    assert step(1.25, 24, include_other=False)[1][0][0] == "hand_interaction_uncertain"


class FakeHands:
    def detect(self, frame, tracks, settings):
        return (palm(23), palm(69))

    def close(self):
        pass


def test_websocket_and_explicit_sample_with_original_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(hand_api, "DATASET", tmp_path)
    camera = Camera(lambda _: FakeCapture())
    hands = HandService(camera, FakeHands)
    worker = DetectionService(camera, FakeModel, hands=hands)
    with TestClient(create_app(camera, worker)) as api:
        assert api.post("/api/hands/samples").status_code == 422
        assert api.post("/api/hands/samples", json={"confirmed": True}).status_code == 409
        assert api.put("/api/hands/settings", json={"enabled": True, "target_fps": 500}).status_code == 422
        api.put("/api/hands/settings", json={"enabled": True, "target_fps": 20, "strategy": "full"}).raise_for_status()
        api.put("/api/detection/settings", json={"enabled": True}).raise_for_status()
        api.post("/api/camera/connect", json={"kind": "usb", "source": 0}).raise_for_status()
        status = until(hands.status, lambda current: current.state == "running")
        assert len(status.hands) == 2 and len(status.hands[0].landmarks) == 21
        assert list(tmp_path.iterdir()) == []
        with api.websocket_connect("/api/hands/ws") as ws:
            packet = ws.receive_json()
            assert packet["status"]["frame_id"] >= status.frame_id
            assert sum(event["event_type"] == "hand_detected" for event in packet["events"]) == 2
        assert api.post("/api/hands/samples", json={"confirmed": False}).status_code == 422
        response = api.post("/api/hands/samples", json={"confirmed": True})
        assert response.status_code == 201
        metadata = json.loads(api.get(response.json()["metadata_url"]).text)
        assert len(metadata["hands"]) == 2 and len(metadata["hands"][0]["landmarks"]) == 21
        assert metadata["resolution"] == {"width": 96, "height": 64}
        assert metadata["camera_kind"] == "usb"
        assert not np.any(cv2.imread(str(tmp_path / metadata["raw"])))
        assert all((tmp_path / hand["crop"]).is_file() for hand in metadata["hands"])
        assert len(list((tmp_path / "metadata").iterdir())) == 1
        api.post("/api/camera/disconnect").raise_for_status()
        assert api.get("/api/hands/status").json()["state"] == "waiting_video"
        assert api.post("/api/hands/samples", json={"confirmed": True}).status_code == 409
        api.put("/api/hands/settings", json={"enabled": False}).raise_for_status()
        assert api.get("/api/hands/status").json()["state"] == "disabled"


def test_hands_use_the_latest_camera_frame_without_person_detection():
    camera = Camera(lambda _: FakeCapture())
    hands = HandService(camera, FakeHands)
    worker = DetectionService(camera, FakeModel, hands=hands)
    with TestClient(create_app(camera, worker)) as api:
        api.put("/api/hands/settings", json={"enabled": True}).raise_for_status()
        api.post("/api/camera/connect", json={"kind": "usb", "source": 0}).raise_for_status()
        status = until(hands.status, lambda result: result.state == "running")
        assert len(status.hands) == 2
        assert status.tracking_session_id is None
        assert api.get("/api/detection/status").json()["state"] == "disabled"
        assert all(hand.person_track_id is None for hand in status.hands)
