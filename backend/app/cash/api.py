from asyncio import to_thread, wait_for
from tempfile import NamedTemporaryFile
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ValidationError
from starlette.background import BackgroundTask

from ..camera import Camera
from ..streaming import mjpeg_response
from .importers import MAX_ARCHIVE, import_zip
from .live import LiveCash
from .models import Acquisition, Annotation, CashSettings, Edit, ReviewRequest
from .store import CATALOG, MAX_IMAGE, Conflict, DatasetError, DatasetStore, decode_image, encode


class ArchiveOptions(BaseModel):
    acquisition: Acquisition
    format: str = "auto"
    mapping: dict[str, str] = {}


def cash_router(camera: Camera, store: DatasetStore, cash: LiveCash) -> APIRouter:
    router = APIRouter(prefix="/api/cash")

    @router.get("/catalog")
    def catalog():
        summary = store.statistics()
        references = {path.name.split("--")[0] for path in (store.root / "references").glob("*.png")}
        return [dict(item,
                     image_status="reference" if item["id"] in references else
                     "sample" if summary["images_by_class"][item["id"]] else "unavailable",
                     training_status="active" if item["id"] in cash.engine.trained_classes else item["training_status"])
                for item in CATALOG]

    @router.get("/sources")
    def sources():
        store.setup()
        return FileResponse(store.root / "sources.json", media_type="application/json")

    @router.get("/statistics")
    def statistics():
        return store.statistics()

    @router.get("/samples")
    def samples(offset: int = Query(0, ge=0), limit: int = Query(48, ge=1, le=100), pending: bool = False):
        values = [sample for sample in store.all() if
                  sample.status != "rejected" and (not pending or sample.status == "pending")]
        return {"total": len(values), "items": values[offset:offset+limit]}

    @router.get("/samples/{sample_id}")
    def sample(sample_id: UUID):
        return checked(store.get, sample_id)

    @router.get("/samples/{sample_id}/image")
    def image(sample_id: UUID):
        selected = checked(store.get, sample_id)
        return FileResponse(store.image(selected), media_type="image/png")

    @router.put("/samples/{sample_id}")
    def edit(sample_id: UUID, request: Edit):
        return checked(store.edit, sample_id, request)

    @router.delete("/samples/{sample_id}", status_code=204)
    def reject(sample_id: UUID):
        checked(store.reject, sample_id)
        return Response(status_code=204)

    @router.post("/samples/{sample_id}/references/{index}", status_code=201)
    def reference(sample_id: UUID, index: int):
        file = checked(store.reference, sample_id, index)
        return {"reference": file.name}

    @router.post("/capture", status_code=201)
    def capture(request: Acquisition):
        frame = camera.latest_frame()
        if frame is None:
            raise HTTPException(409, "La cámara todavía no entrega video.")
        return checked(store.add, frame.image, "captura.png", request, None, frame.sequence, frame.timestamp)

    @router.post("/images", status_code=201)
    async def upload(request: Request, acquisition: str, filename: str = "imagen"):
        meta = parsed(Acquisition, acquisition)
        data = await limited_body(request, MAX_IMAGE)
        return await to_thread(lambda: checked(store.add, checked(decode_image, data), filename, meta))

    @router.post("/import")
    async def batch(request: Request, options: str):
        params = parsed(ArchiveOptions, options)
        payload = await limited_body(request, MAX_ARCHIVE)
        return await to_thread(checked, import_zip, store, payload, params.acquisition, params.format, params.mapping)

    @router.get("/export")
    def export():
        with NamedTemporaryFile(suffix=".zip", delete=False) as temp:
            path = Path(temp.name)
        try:
            store.export(path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return FileResponse(path, filename="rcm-cash-yolo.zip", media_type="application/zip",
                            background=BackgroundTask(path.unlink, missing_ok=True))

    @router.get("/status")
    def status():
        return cash.status()

    @router.put("/settings")
    def settings(request: CashSettings):
        return cash.configure(request)

    @router.get("/frozen")
    def frozen():
        pair = cash.freeze()
        if pair is None:
            raise HTTPException(409, "Aún no hay un fotograma de efectivo procesado.")
        frame, snapshot = pair
        return {"status": snapshot, "width": frame.image.shape[1], "height": frame.image.shape[0]}

    @router.get("/frozen/{frame_id}/image")
    def frozen_image(frame_id: int):
        pair = cash.freeze()
        if pair is None or pair[0].sequence != frame_id:
            raise HTTPException(409, "El fotograma dejó de estar disponible.")
        return Response(checked(encode, pair[0].image), media_type="image/png")

    @router.post("/review", status_code=201)
    def review(request: ReviewRequest):
        saved = checked(cash.review, request)
        if saved is None:
            raise HTTPException(409, "El fotograma cambió. Vuelve a capturar la predicción.")
        return saved

    @router.post("/review/latest", status_code=201)
    def review_latest(request: Acquisition):
        pair = cash.freeze()
        if pair is None:
            raise HTTPException(409, "Aún no hay un fotograma de efectivo procesado.")
        frame, snapshot = pair
        proposed = [Annotation(class_id=item.class_id or "unknown", box=item.box,
                               occluded=item.state == "OCCLUDED") for item in snapshot.objects]
        return checked(store.add, frame.image, "revision-camara.png", request, proposed, frame.sequence, frame.timestamp)

    @router.get("/stream")
    def stream():
        generation = cash.stream_generation()
        if generation is None:
            raise HTTPException(409, "Espera al primer fotograma procesado.")
        return mjpeg_response(cash, generation)

    @router.websocket("/ws")
    async def updates(socket: WebSocket):
        await socket.accept()
        previous = None
        known_training = set()
        cursor = 0
        try:
            while True:
                snapshot = await to_thread(cash.status)
                cursor, events = store.events.since(cursor)
                training = await to_thread(store.events.training_tail)
                for item in training:
                    if item["event_id"] not in known_training:
                        events.append(item)
                known_training = {item["event_id"] for item in training}
                if snapshot != previous or events:
                    await socket.send_json({"status": snapshot.model_dump(mode="json"), "events": events[-64:]})
                    previous = snapshot
                try:
                    message = await wait_for(socket.receive(), timeout=0.33)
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


async def limited_body(request: Request, size: int) -> bytes:
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "El archivo debe enviarse como application/octet-stream.")
    output = bytearray()
    async for chunk in request.stream():
        if len(output) + len(chunk) > size:
            raise HTTPException(413, "Archivo demasiado grande.")
        output.extend(chunk)
    return bytes(output)


def parsed(model, text: str):
    try:
        return model.model_validate_json(text)
    except ValidationError as error:
        raise HTTPException(422, "Revisa los permisos, el origen y los datos de importación.") from error


def checked(operation, *values):
    try:
        return operation(*values)
    except KeyError as error:
        raise HTTPException(404, "Muestra no encontrada.") from error
    except Conflict as error:
        raise HTTPException(409, str(error)) from error
    except DatasetError as error:
        raise HTTPException(422, str(error)) from error
