from asyncio import to_thread
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from .camera import Camera
from .cash.api import cash_router
from .cash.live import LiveCash
from .cash.store import MODEL_ROOT, DatasetStore
from .detection import DetectionService
from .detection_models import DetectionSettings, DetectionStatus
from .hands.api import hands_router
from .ml.active_learning import ActiveLearningQueue
from .ml.api import ml_router
from .ml.registry import ModelRegistry
from .ml.trainer import TrainingManager
from .models import CameraConfig, CameraStatus
from .streaming import mjpeg as mjpeg, mjpeg_response, send_updates
from .tracking_api import tracking_router


def create_app(
    camera: Camera | None = None,
    detection: DetectionService | None = None,
    cash_store: DatasetStore | None = None,
    model_registry: ModelRegistry | None = None,
) -> FastAPI:
    camera = Camera() if camera is None else camera
    detection = DetectionService(camera) if detection is None else detection
    store = cash_store if cash_store is not None else DatasetStore()
    registry = model_registry if model_registry is not None else ModelRegistry(MODEL_ROOT)
    active_learning = ActiveLearningQueue(store)
    cash = LiveCash(camera, detection.hands, store, active_learning=active_learning)
    cash.engine.model_root = registry.root
    trainer = TrainingManager(store, registry)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await to_thread(cash.close)
            await to_thread(detection.close)
            await to_thread(camera.close)

    app = FastAPI(title="RCM SmartCash", lifespan=lifespan)
    app.include_router(tracking_router(detection))
    app.include_router(hands_router(detection.hands))
    app.include_router(cash_router(camera, store, cash))
    app.include_router(ml_router(store, cash, registry, trainer, active_learning))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, _):
        if request.url.path.startswith("/api/ml/"):
            return JSONResponse(status_code=422, content={"detail": "Revisa los parámetros de entrenamiento, dataset o modelo."})
        if request.url.path.startswith("/api/cash/"):
            return JSONResponse(status_code=422, content={"detail": "Revisa los datos de efectivo y la autorización."})
        if request.url.path.startswith("/api/tracking/"):
            return JSONResponse(status_code=422, content={"detail": "Revisa los datos de seguimiento."})
        if request.url.path.startswith("/api/hands/"):
            return JSONResponse(status_code=422, content={"detail": "Revisa los ajustes de detección de manos."})
        detail = (
            "Revisa si el umbral y la resolución de inferencia son válidos."
            if request.url.path == "/api/detection/settings"
            else "Revisa el tipo de cámara y el índice USB o la URL de video."
        )
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/api/camera/status", response_model=CameraStatus)
    def camera_status():
        return camera.status()

    @app.post("/api/camera/connect", response_model=CameraStatus, status_code=202)
    def connect(config: CameraConfig):
        result = camera.connect(config)
        detection.refresh_tracking()
        return result

    @app.post("/api/camera/disconnect", response_model=CameraStatus)
    def disconnect():
        result = camera.disconnect()
        detection.refresh_tracking()
        return result

    @app.get("/api/camera/stream", response_class=StreamingResponse)
    async def stream():
        generation = camera.stream_generation()
        if generation is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "La cámara está desconectada.")
        return mjpeg_response(camera, generation)

    @app.websocket("/api/camera/ws")
    async def camera_events(websocket: WebSocket):
        await send_updates(websocket, camera.status)

    @app.get("/api/detection/status", response_model=DetectionStatus)
    def detection_status():
        return detection.status()

    @app.put("/api/detection/settings", response_model=DetectionStatus)
    def detection_settings(settings: DetectionSettings):
        return detection.configure(settings)

    @app.get("/api/detection/stream", response_class=StreamingResponse)
    async def detection_stream():
        generation = detection.stream_generation()
        if generation is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "Activa la cámara y la detección.")
        return mjpeg_response(detection, generation)

    @app.websocket("/api/detection/ws")
    async def detection_events(websocket: WebSocket):
        await send_updates(websocket, detection.status)

    return app


app = create_app()
