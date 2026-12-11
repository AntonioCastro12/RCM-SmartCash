from asyncio import to_thread, wait_for

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from .detection import DetectionService
from .tracking import SelectionError
from .tracking_models import TrackingMessage, TrackingReference, TrackingSettings, TrackingStatus


def tracking_router(detection: DetectionService) -> APIRouter:
    router = APIRouter(prefix="/api/tracking")

    @router.get("/status", response_model=TrackingStatus)
    def status():
        return detection.refresh_tracking().status()

    @router.put("/settings", response_model=TrackingStatus)
    def configure(settings: TrackingSettings):
        service = detection.refresh_tracking()
        service.configure(settings)
        return service.status()

    @router.post("/reset", response_model=TrackingStatus)
    def reset():
        service = detection.refresh_tracking()
        service.reset()
        return service.status()

    @router.put("/employee", response_model=TrackingStatus)
    def select(reference: TrackingReference):
        service = detection.refresh_tracking()
        try:
            service.select(reference)
        except SelectionError as error:
            raise HTTPException(409, str(error)) from error
        return service.status()

    @router.delete("/employee", response_model=TrackingStatus)
    def deselect():
        service = detection.refresh_tracking()
        service.deselect()
        return service.status()

    @router.websocket("/ws")
    async def events(websocket: WebSocket):
        await websocket.accept()
        previous = None
        cursor = 0
        try:
            while True:
                current, cursor, events = await to_thread(snapshot, cursor)
                if current != previous or events:
                    data = TrackingMessage(status=current, events=events)
                    await websocket.send_json(data.model_dump(mode="json"))
                    previous = current
                try:
                    message = await wait_for(websocket.receive(), timeout=0.2)
                except TimeoutError:
                    continue
                if message["type"] == "websocket.disconnect":
                    return
        except (WebSocketDisconnect, OSError):
            return

    def snapshot(cursor: int):
        service = detection.refresh_tracking()
        current = service.status()
        cursor, events = service.events_since(cursor)
        return current, cursor, events

    return router
