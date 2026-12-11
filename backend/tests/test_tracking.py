from datetime import datetime, timezone
from time import perf_counter, sleep

import pytest
from fastapi.testclient import TestClient

from app.camera import Camera
from app.detection import DetectionService
from app.detection_models import PersonDetection
from app.main import create_app
from app.models import CameraConfig
from app.tracking import SelectionError, TrackingService
from app.tracking_models import TrackingReference, TrackingSettings
from test_detection import FakeCapture, until


def person(x: int) -> PersonDetection:
    return PersonDetection(
        x1=x, y1=10, x2=x + 24, y2=55, confidence=0.92, detected_at=datetime.now(timezone.utc),
    )


def process(service, frame, *people, source=1):
    return service.process(source, frame, 120, 64, people, "cpu", perf_counter())


@pytest.fixture
def byte_track(monkeypatch):
    pytest.importorskip("lap")
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    pytest.importorskip("ultralytics")
    service = TrackingService()
    service.configure(TrackingSettings(enabled=True, recovery_seconds=0.5))
    return service


def test_multiple_tracks_survive_a_short_occlusion_and_expire_safely(byte_track):
    first = process(byte_track, 1, person(8), person(75))
    assert first.active_count == 2
    selected, other = first.tracks
    reference = TrackingReference(
        camera_id=selected.camera_id, tracking_session_id=selected.tracking_session_id,
        track_id=selected.track_id,
    )
    byte_track.select(reference)
    moving = process(byte_track, 2, person(10), person(74))
    assert [track.track_id for track in moving.tracks] == [selected.track_id, other.track_id]
    assert moving.employee.center_position.x == 22
    missed = process(byte_track, 3, person(73))
    assert missed.active_count == 1 and missed.lost_count == 1
    assert missed.employee.tracking_status == "lost"
    with pytest.raises(SelectionError):
        byte_track.select(reference)
    recovered = process(byte_track, 4, person(11), person(75))
    assert recovered.employee.track_id == selected.track_id
    assert recovered.employee.tracking_status == "active"
    assert None in recovered.employee.trajectory

    process(byte_track, 5, person(75))
    sleep(0.52)
    retired = process(byte_track, 6, person(11), person(75))
    assert retired.employee.tracking_status == "ended"
    with pytest.raises(SelectionError):
        byte_track.select(reference)
    for frame in range(7, 37):
        new = process(byte_track, frame, person(11), person(75))
    assert new.active_count == 2
    assert {track.track_id for track in new.tracks}.isdisjoint({selected.track_id})
    assert all(len(track.trajectory) <= 24 and not track.is_selected_employee for track in new.tracks)
    assert new.employee.track_id == selected.track_id
    byte_track.select(new.tracks[0])
    assert byte_track.status().employee.track_id != selected.track_id
    byte_track.deselect()
    assert byte_track.status().employee is None
    _, events = byte_track.events_since(0)
    assert len({event.event_id for event in events}) == len(events)
    assert {
        "person_detected", "person_tracking_started", "person_tracking_lost", "person_tracking_recovered",
        "person_tracking_ended", "employee_selected", "employee_selection_lost", "employee_deselected",
    }.issubset({event.event_type for event in events})


class FakeTracker:
    def update(self, people):
        return {index: entry for index, entry in enumerate(people, start=1)}

    def discard(self, expired):
        pass


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.calls = 0

    def predict(self, frame, settings):
        self.calls += 1
        return (person(5), person(40))


def test_websocket_selection_restart_and_disconnect():
    camera = Camera(lambda _: FakeCapture(), retry_delay=0.1)
    model = FakeModel()
    tracker = TrackingService(FakeTracker)
    worker = DetectionService(camera, lambda: model, tracker)
    with TestClient(create_app(camera, worker)) as api:
        with api.websocket_connect("/api/tracking/ws") as ws:
            assert ws.receive_json()["status"]["state"] == "disabled"
            assert api.put("/api/tracking/settings", json={"enabled": True, "recovery_seconds": 0}).status_code == 422
            api.put("/api/tracking/settings", json={"enabled": True}).raise_for_status()
            api.put("/api/detection/settings", json={"enabled": True}).raise_for_status()
            api.post("/api/camera/connect", json={"kind": "usb", "source": 0}).raise_for_status()
            first = until(tracker.status, lambda status: status.active_count == 2)
            assert 0 < model.calls <= camera.latest_frame().sequence
            ref = first.tracks[0].model_dump(include=set(TrackingReference.model_fields))
            selected = api.put("/api/tracking/employee", json=ref)
            assert selected.json()["employee"]["track_id"] == ref["track_id"]
            for _ in range(10):
                message = ws.receive_json()
                if any(event["event_type"] == "employee_selected" for event in message["events"]):
                    break
            else:
                pytest.fail("employee_selected was not delivered")
            api.post("/api/tracking/reset").raise_for_status()
            second = until(tracker.status, lambda status: status.active_count == 2)
            assert second.tracking_session_id != first.tracking_session_id
            assert second.employee.tracking_status == "ended"
            assert api.put("/api/tracking/employee", json=ref).status_code == 409
            api.post("/api/camera/disconnect").raise_for_status()
            disconnected = api.get("/api/tracking/status").json()
            assert disconnected["state"] == "waiting_video"
            assert disconnected["tracking_session_id"] is None
            assert disconnected["active_count"] is None
            assert api.delete("/api/tracking/employee").json()["employee"] is None
