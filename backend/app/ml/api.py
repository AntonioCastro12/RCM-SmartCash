"""Protected REST API and WebSocket endpoints for RCM SmartCash Phase 6 ML Lifecycle."""
from __future__ import annotations

from asyncio import to_thread, wait_for
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from ..cash.live import LiveCash
from ..cash.models import Acquisition, Annotation
from ..cash.store import DatasetError, DatasetStore
from .active_learning import ActiveLearningQueue
from .dataset_ops import (
    audit_dataset,
    create_dataset_version,
    export_pilot_dataset_bundle,
    import_pilot_dataset_bundle,
    list_dataset_versions,
)
from .hardware import detect_hardware
from .registry import ModelRegistry, RegistryError
from .security import OperationMode, SecurityConfig, require_admin_access, require_ml_access
from .trainer import TrainingManager, TrainingRequest

MAX_UPLOAD_ZIP = 512 * 1024 * 1024


class ModeUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation_mode: OperationMode | None = None
    retention_days: int | None = Field(default=None, ge=1, le=3650)


class ValidateDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_train_per_class: int = Field(default=5, ge=1, le=1000)
    min_val_per_class: int = Field(default=1, ge=1, le=500)
    min_test_per_class: int = Field(default=1, ge=1, le=500)


class CreateVersionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    train_ratio: float = Field(default=0.70, gt=0.05, lt=0.95)
    val_ratio: float = Field(default=0.20, gt=0.02, lt=0.80)
    test_ratio: float = Field(default=0.10, gt=0.02, lt=0.80)
    seed: int = Field(default=42, ge=0, le=999999)
    respect_existing_splits: bool = True
    min_train_per_class: int = Field(default=5, ge=1, le=1000)
    min_val_per_class: int = Field(default=1, ge=1, le=500)
    min_test_per_class: int = Field(default=1, ge=1, le=500)
    notes: str = Field(default="", max_length=300)


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_model_id: str | None = None


class RejectModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(default="", max_length=300)


class ExportModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["onnx", "openvino", "tensorrt"] = "onnx"
    imgsz: Literal[320, 416, 512, 640, 960, 1280] = 640
    half: bool = False
    int8: bool = False


class ThresholdsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thresholds: dict[str, float]


class ActiveApproveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    annotations: list[Annotation] = Field(max_length=300)
    acquisition: Acquisition
    approve_for_training: bool = True


class ActiveRejectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(default="", max_length=300)


async def _read_binary(request: Request, max_bytes: int = MAX_UPLOAD_ZIP) -> bytes:
    output = bytearray()
    async for chunk in request.stream():
        if len(output) + len(chunk) > max_bytes:
            raise HTTPException(status_code=413, detail="Archivo demasiado grande.")
        output.extend(chunk)
    return bytes(output)


def ml_router(
    store: DatasetStore,
    cash: LiveCash,
    registry: ModelRegistry,
    trainer: TrainingManager,
    active_learning: ActiveLearningQueue,
) -> APIRouter:
    router = APIRouter(prefix="/api/ml")
    security = SecurityConfig(registry.root)

    # --- Operation mode & hardware ---
    @router.get("/mode")
    def get_mode(_actor: str = Depends(require_ml_access)):
        return security.get_config()

    @router.put("/mode")
    def update_mode(req: ModeUpdateRequest, actor: str = Depends(require_admin_access)):
        try:
            return security.set_config(req.operation_mode, req.retention_days, actor=actor)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @router.get("/hardware")
    def hardware(_actor: str = Depends(require_ml_access)):
        hw = detect_hardware(registry.root).to_dict()
        hw["base_models"] = trainer.available_base_models()
        return hw

    # --- Dataset audit, validation, versioning, portable export/import ---
    @router.get("/dataset/audit")
    def get_dataset_audit(
        min_train: int = Query(5, ge=1, le=1000),
        min_val: int = Query(1, ge=1, le=500),
        min_test: int = Query(1, ge=1, le=500),
        _actor: str = Depends(require_ml_access),
    ):
        return audit_dataset(store, min_train, min_val, min_test)

    @router.post("/dataset/validate")
    def validate_dataset(req: ValidateDatasetRequest, _actor: str = Depends(require_ml_access)):
        trainer.emit_event("dataset_validation_started")
        report = audit_dataset(store, req.min_train_per_class, req.min_val_per_class, req.min_test_per_class)
        trainer.emit_event(
            "dataset_validation_completed",
            ready_for_training=report["ready_for_training"],
            total_images=report["total_images"],
            eligible_classes=report["eligible_classes"],
            blocking_issues=report["blocking_issues"],
        )
        return report

    @router.get("/dataset/versions")
    def dataset_versions(_actor: str = Depends(require_ml_access)):
        return {"versions": list_dataset_versions(store)}

    @router.post("/dataset/versions", status_code=201)
    def create_version(req: CreateVersionRequest, actor: str = Depends(require_ml_access)):
        try:
            manifest = create_dataset_version(
                store,
                train_ratio=req.train_ratio,
                val_ratio=req.val_ratio,
                test_ratio=req.test_ratio,
                seed=req.seed,
                respect_existing_splits=req.respect_existing_splits,
                min_train_per_class=req.min_train_per_class,
                min_val_per_class=req.min_val_per_class,
                min_test_per_class=req.min_test_per_class,
                notes=req.notes,
            )
            security.record_audit("dataset_version_created", actor=actor, details={"version_id": manifest["version_id"]})
            return manifest
        except DatasetError as err:
            raise HTTPException(422, str(err)) from err

    @router.get("/dataset/export")
    def export_dataset_bundle(_actor: str = Depends(require_ml_access)):
        with NamedTemporaryFile(suffix=".zip", delete=False) as temp:
            path = Path(temp.name)
        try:
            export_pilot_dataset_bundle(store, path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return FileResponse(
            path,
            filename="rcm-smartcash-dataset-bundle.zip",
            media_type="application/zip",
            background=BackgroundTask(path.unlink, missing_ok=True),
        )

    @router.post("/dataset/import")
    async def import_dataset_bundle(request: Request, actor: str = Depends(require_admin_access)):
        payload = await _read_binary(request)
        try:
            result = await to_thread(import_pilot_dataset_bundle, store, payload)
            security.record_audit("dataset_bundle_imported", actor=actor, details=result)
            return result
        except DatasetError as err:
            raise HTTPException(422, str(err)) from err

    # --- Training jobs ---
    @router.get("/training/jobs")
    def list_jobs(_actor: str = Depends(require_ml_access)):
        return {"jobs": trainer.list_jobs()}

    @router.get("/training/jobs/{job_id}")
    def get_job(job_id: str, _actor: str = Depends(require_ml_access)):
        try:
            return trainer.get_job(job_id)
        except KeyError as err:
            raise HTTPException(404, "Trabajo de entrenamiento no encontrado.") from err

    @router.get("/training/jobs/{job_id}/logs")
    def get_job_logs(job_id: str, tail: int = Query(200, ge=10, le=2000), _actor: str = Depends(require_ml_access)):
        try:
            trainer.get_job(job_id)
        except KeyError as err:
            raise HTTPException(404, "Trabajo de entrenamiento no encontrado.") from err
        return {"job_id": job_id, "lines": trainer.get_logs(job_id, tail=tail)}

    @router.post("/training/start", status_code=202)
    def start_training(req: TrainingRequest, actor: str = Depends(require_ml_access)):
        try:
            return trainer.start_training(req, actor=actor)
        except PermissionError as err:
            raise HTTPException(403, str(err)) from err
        except RuntimeError as err:
            raise HTTPException(409, str(err)) from err
        except DatasetError as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/training/jobs/{job_id}/cancel")
    def cancel_training(job_id: str, actor: str = Depends(require_ml_access)):
        try:
            return trainer.cancel_training(job_id, actor=actor)
        except KeyError as err:
            raise HTTPException(404, "Trabajo de entrenamiento no encontrado.") from err

    @router.post("/training/jobs/{job_id}/resume", status_code=202)
    def resume_training(job_id: str, actor: str = Depends(require_ml_access)):
        try:
            return trainer.resume_training(job_id, actor=actor)
        except KeyError as err:
            raise HTTPException(404, "Trabajo de entrenamiento no encontrado.") from err
        except PermissionError as err:
            raise HTTPException(403, str(err)) from err
        except RuntimeError as err:
            raise HTTPException(409, str(err)) from err
        except DatasetError as err:
            raise HTTPException(422, str(err)) from err

    # --- Model Registry ---
    @router.get("/models")
    def list_models(_actor: str = Depends(require_ml_access)):
        models = registry.list_models()
        active = registry.get_active()
        return {"active_model_id": active["model_id"] if active else None, "models": models}

    @router.get("/models/compare")
    def compare_models(ids: str = Query(..., description="Comma-separated model IDs"), _actor: str = Depends(require_ml_access)):
        model_ids = [item.strip() for item in ids.split(",") if item.strip()]
        try:
            return registry.compare_models(model_ids)
        except KeyError as err:
            raise HTTPException(404, f"Modelo no encontrado: {err}") from err
        except RegistryError as err:
            raise HTTPException(422, str(err)) from err

    @router.get("/models/{model_id}")
    def get_model(model_id: str, _actor: str = Depends(require_ml_access)):
        try:
            return registry.get_model(model_id)
        except KeyError as err:
            raise HTTPException(404, "Modelo no encontrado.") from err

    @router.post("/models/{model_id}/approve")
    def approve_model(model_id: str, actor: str = Depends(require_admin_access)):
        try:
            record = registry.approve_model(model_id, actor=actor)
            trainer.emit_event("model_approved", model_id=model_id, version=record["version"])
            return record
        except KeyError as err:
            raise HTTPException(404, "Modelo no encontrado.") from err
        except RegistryError as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/models/{model_id}/reject")
    def reject_model(model_id: str, req: RejectModelRequest, actor: str = Depends(require_admin_access)):
        try:
            return registry.reject_model(model_id, actor=actor, reason=req.reason)
        except KeyError as err:
            raise HTTPException(404, "Modelo no encontrado.") from err
        except RegistryError as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/models/{model_id}/activate")
    def activate_model(model_id: str, actor: str = Depends(require_admin_access)):
        try:
            record = registry.activate_model(model_id, actor=actor)
            cash.engine.force_reload_model()
            trainer.emit_event("model_activated", model_id=model_id, version=record["version"])
            return record
        except KeyError as err:
            raise HTTPException(404, "Modelo no encontrado.") from err
        except (RegistryError, ValueError) as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/models/rollback")
    def rollback_model(req: RollbackRequest, actor: str = Depends(require_admin_access)):
        try:
            record = registry.rollback(req.target_model_id, actor=actor)
            cash.engine.force_reload_model()
            trainer.emit_event("model_rollback_completed", model_id=record["model_id"], version=record["version"])
            return record
        except KeyError as err:
            raise HTTPException(404, "Modelo objetivo para rollback no encontrado.") from err
        except (RegistryError, ValueError) as err:
            raise HTTPException(422, str(err)) from err

    @router.put("/models/{model_id}/thresholds")
    def update_thresholds(model_id: str, req: ThresholdsRequest, actor: str = Depends(require_admin_access)):
        try:
            record = registry.update_thresholds(model_id, req.thresholds, actor=actor)
            cash.engine.force_reload_model()
            return record
        except KeyError as err:
            raise HTTPException(404, "Modelo no encontrado.") from err
        except RegistryError as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/models/{model_id}/export")
    async def export_model(model_id: str, req: ExportModelRequest, _actor: str = Depends(require_admin_access)):
        try:
            return await to_thread(registry.export_model, model_id, req.format, req.imgsz, req.half, req.int8)
        except KeyError as err:
            raise HTTPException(404, "Modelo no encontrado.") from err
        except (RegistryError, ValueError) as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/models/import", status_code=201)
    async def import_model(request: Request, actor: str = Depends(require_admin_access)):
        payload = await _read_binary(request)
        try:
            return await to_thread(registry.import_external_model, payload, actor)
        except RegistryError as err:
            raise HTTPException(422, str(err)) from err

    # --- Active Learning Queue ---
    @router.get("/active-learning")
    def list_active_learning(status: str = Query("pending_review"), _actor: str = Depends(require_ml_access)):
        return {"items": active_learning.list_items(status=status)}

    @router.get("/active-learning/{item_id}/image")
    def active_learning_image(item_id: str, _actor: str = Depends(require_ml_access)):
        try:
            return FileResponse(active_learning.image_path(item_id), media_type="image/png")
        except KeyError as err:
            raise HTTPException(404, "Imagen de aprendizaje activo no encontrada.") from err

    @router.post("/active-learning/{item_id}/approve")
    def approve_active_item(item_id: str, req: ActiveApproveRequest, actor: str = Depends(require_ml_access)):
        try:
            res = active_learning.approve_item(item_id, req.annotations, req.acquisition, req.approve_for_training)
            security.record_audit("active_learning_approved", actor=actor, details={"item_id": item_id})
            return res
        except KeyError as err:
            raise HTTPException(404, "Muestra de aprendizaje activo no encontrada.") from err
        except DatasetError as err:
            raise HTTPException(422, str(err)) from err

    @router.post("/active-learning/{item_id}/reject")
    def reject_active_item(item_id: str, req: ActiveRejectRequest, actor: str = Depends(require_ml_access)):
        try:
            res = active_learning.reject_item(item_id, req.reason)
            security.record_audit("active_learning_rejected", actor=actor, details={"item_id": item_id})
            return res
        except KeyError as err:
            raise HTTPException(404, "Muestra de aprendizaje activo no encontrada.") from err

    # --- Audit Log ---
    @router.get("/audit-log")
    def audit_log(limit: int = Query(100, ge=1, le=500), _actor: str = Depends(require_ml_access)):
        return {"entries": security.recent_audit(limit=limit)}

    # --- ML WebSocket ---
    @router.websocket("/ws")
    async def ml_ws(socket: WebSocket):
        await socket.accept()
        seen_ids: set[str] = set()
        last_jobs_sig = ""
        try:
            while True:
                jobs = await to_thread(trainer.list_jobs)
                events = await to_thread(trainer.recent_events, 60)
                new_events = [ev for ev in events if ev.get("event_id") not in seen_ids]
                for ev in new_events:
                    if ev.get("event_id"):
                        seen_ids.add(ev["event_id"])
                if len(seen_ids) > 400:
                    seen_ids = {ev["event_id"] for ev in events if ev.get("event_id")}
                active_job = next((j for j in jobs if j.get("status") in ("QUEUED", "RUNNING")), jobs[0] if jobs else None)
                jobs_sig = f"{len(jobs)}:{active_job.get('job_id') if active_job else ''}:{active_job.get('updated_at') if active_job else ''}"
                if new_events or jobs_sig != last_jobs_sig:
                    last_jobs_sig = jobs_sig
                    await socket.send_json({
                        "mode": security.get_mode(),
                        "active_job": active_job,
                        "events": new_events,
                    })
                try:
                    msg = await wait_for(socket.receive(), timeout=0.6)
                except TimeoutError:
                    continue
                if msg["type"] == "websocket.disconnect":
                    return
        except (OSError, WebSocketDisconnect):
            return
        except RuntimeError as err:
            if "after sending 'websocket.close'" not in str(err):
                raise

    return router
