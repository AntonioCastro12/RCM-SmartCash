from threading import Event

import pytest
from fastapi.testclient import TestClient

from app.camera import Camera
from app.main import create_app


def test_status_connect_disconnect_and_websocket():
    opening = Event()

    def fail_to_open(_):
        opening.wait(timeout=3)
        raise RuntimeError("rtsp://ocultar:secreto@example.test/live")

    camera = Camera(fail_to_open, retry_delay=10)
    with TestClient(create_app(camera)) as client:
        disconnected = {
            "state": "disconnected", "kind": None, "resolution": None, "fps": None, "error": None,
        }
        assert client.get("/api/camera/status").json() == disconnected
        assert client.get("/api/camera/stream").status_code == 409

        with client.websocket_connect("/api/camera/ws") as socket:
            assert socket.receive_json() == disconnected
            response = client.post("/api/camera/connect", json={
                "kind": "rtsp", "source": "rtsp://ocultar:secreto@example.test/live",
            })
            assert response.status_code == 202
            assert response.json()["state"] == "connecting"
            assert socket.receive_json()["state"] == "connecting"
            opening.set()
            retry = socket.receive_json()
            assert retry["state"] == "reconnecting"
            assert retry["error"] == "Error al procesar el video."
            assert client.post("/api/camera/disconnect").json() == disconnected
            assert socket.receive_json() == disconnected
        assert client.get("/api/camera/status").json() == disconnected


@pytest.mark.parametrize(("kind", "source"), [
    ("usb", "0"),
    ("usb", True),
    ("usb", -1),
    ("http", "rtsp://example.test/live"),
    ("http", "http://example.test:0/video"),
    ("rtsp", "rtsp:///live"),
    ("rtsp", "http://user:secret@example.test/video"),
])
def test_invalid_camera_does_not_expose_submitted_source(kind, source):
    with TestClient(create_app()) as client:
        response = client.post("/api/camera/connect", json={"kind": kind, "source": source})
        assert response.status_code == 422
        assert "secret" not in response.text
        assert client.get("/api/camera/status").json()["state"] == "disconnected"
