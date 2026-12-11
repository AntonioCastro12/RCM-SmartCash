from asyncio import to_thread, wait_for
from uuid import UUID

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from ..streaming import mjpeg_response
from .collection import DATASET, collect
from .models import HandSettings, HandStatus, SampleRequest, SavedSample
from .service import HandService


def hands_router(service: HandService) -> APIRouter:
    router = APIRouter(prefix="/api/hands")

    @router.get("/status", response_model=HandStatus)
    def status():
        return service.status()

    @router.put("/settings", response_model=HandStatus)
    def settings(values: HandSettings):
        return service.configure(values)

    @router.get("/stream")
    async def stream():
        generation = service.stream_generation()
        if generation is None:
            raise HTTPException(409, "Espera un fotograma procesado por MediaPipe.")
        return mjpeg_response(service, generation)

    @router.post("/samples", status_code=201, response_model=SavedSample)
    def save_sample(_: SampleRequest):
        current = service.sample()
        if current is None:
            raise HTTPException(409, "Espera un fotograma con manos activas.")
        pending, status = current
        try:
            sample_id = collect(pending.frame.image, status, pending.camera_kind, DATASET)
        except (OSError, ValueError) as error:
            raise HTTPException(500, "No se pudo guardar la muestra en el disco local.") from error
        return {"sample_id": sample_id, "metadata_url": f"/api/hands/samples/{sample_id}/metadata"}

    @router.get("/samples/{sample_id}/metadata")
    def metadata(sample_id: UUID):
        path = DATASET / "metadata" / f"{sample_id}.json"
        if not path.is_file():
            raise HTTPException(404, "Muestra no encontrada.")
        return FileResponse(path, filename=f"{sample_id}.json", media_type="application/json")

    @router.websocket("/ws")
    async def events(socket: WebSocket):
        await socket.accept()
        previous = None
        cursor = 0
        try:
            while True:
                current, cursor, events = await to_thread(service.updates, cursor)
                if previous != current or events:
                    await socket.send_json({
                        "status": current.model_dump(mode="json"),
                        "events": [event.model_dump(mode="json") for event in events[-32:]],
                    })
                    previous = current
                try:
                    message = await wait_for(socket.receive(), timeout=0.2)
                except TimeoutError:
                    continue
                if message["type"] == "websocket.disconnect":
                    return
        except (OSError, WebSocketDisconnect):
            return
        except RuntimeError as error:
            if "after sending 'websocket.close'" not in str(error):
                raise

    return router
