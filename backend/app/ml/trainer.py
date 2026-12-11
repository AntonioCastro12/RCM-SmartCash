"""Out-of-process Training Job Manager for RCM SmartCash Phase 6."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from threading import RLock
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..cash.events import event
from ..cash.store import MODEL_ROOT, DatasetError, DatasetStore, atomic
from .hardware import detect_hardware, validate_resource_budget
from .registry import ModelRegistry
from .security import SecurityConfig, safe_resolve_under

BACKEND_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


class TrainingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version: str = Field(min_length=1, max_length=120)
    base_model: str = Field(default="yolo11n.pt", max_length=120)
    epochs: int = Field(default=100, ge=1, le=500)
    batch_size: int | None = Field(default=None, ge=1, le=128)
    imgsz: Literal[320, 416, 512, 640, 960, 1280] = 640
    lr0: float = Field(default=0.01, gt=0.00001, le=0.5)
    optimizer: Literal["auto", "SGD", "Adam", "AdamW", "RMSProp"] = "auto"
    weight_decay: float = Field(default=0.0005, ge=0.0, le=0.1)
    patience: int = Field(default=20, ge=1, le=200)
    workers: int = Field(default=0, ge=0, le=16)
    device: str = Field(default="auto", max_length=24)
    seed: int = Field(default=42, ge=0, le=999999)
    amp: bool = True
    resume_checkpoint: str | None = None
    enable_augmentation: bool = False
    permit_transform: bool = False
    architecture_mode: Literal["unified", "banknotes_only", "coins_only"] = "unified"
    version_label: str | None = Field(default=None, max_length=80)
    authorized_start: Literal[True] = True
    allow_technical_smoke_test: bool = False


class TrainingManager:
    """Orchestrates non-blocking ML training jobs in an independent Python process."""

    def __init__(self, store: DatasetStore, registry: ModelRegistry, base_models_dir: Path = BACKEND_MODELS_DIR):
        self.store = store
        self.registry = registry
        self.base_models_dir = base_models_dir
        self.jobs_dir = registry.root / "jobs"
        self.events_file = registry.root / "jobs" / "ml_events.jsonl"
        self.security = SecurityConfig(registry.root)
        self._lock = RLock()
        self._processes: dict[str, subprocess.Popen] = {}

    def setup(self) -> None:
        self.registry.setup()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def emit_event(self, event_type: str, **fields: Any) -> dict[str, Any]:
        self.setup()
        payload = event(event_type, **fields)
        with self.events_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return payload

    def available_base_models(self) -> list[dict[str, Any]]:
        models = []
        if self.base_models_dir.is_dir():
            for pt in sorted(self.base_models_dir.glob("*.pt")):
                models.append({
                    "name": pt.name,
                    "path": str(pt),
                    "size_mb": round(pt.stat().st_size / (1024 ** 2), 2),
                })
        return models

    def _resolve_base_model(self, name: str) -> Path:
        clean_name = Path(name).name
        if not clean_name.endswith(".pt"):
            raise DatasetError("El modelo base debe ser un archivo .pt local válido.")
        candidate = safe_resolve_under(self.base_models_dir, clean_name)
        if not candidate.is_file():
            raise DatasetError(
                f"Modelo base '{clean_name}' no encontrado en {self.base_models_dir}. Descárgalo localmente antes de entrenar."
            )
        return candidate

    def _active_job(self) -> dict[str, Any] | None:
        for job in self.list_jobs():
            if job.get("status") in ("QUEUED", "RUNNING"):
                pid = job.get("pid")
                proc = self._processes.get(job["job_id"])
                if proc is not None and proc.poll() is None:
                    return job
                if pid and self._pid_alive(pid):
                    return job
                # Reconcile stale process state
                job["status"] = "FAILED"
                job["error"] = "El proceso de entrenamiento terminó inesperadamente."
                atomic(self.jobs_dir / f"{job['job_id']}.json", json.dumps(job, indent=2).encode("utf-8"))
        return None

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            import psutil

            return psutil.pid_exists(pid) and psutil.Process(pid).is_running()
        except Exception:
            return False

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            self.setup()
            jobs = []
            for path in sorted(self.jobs_dir.glob("job-*.json"), reverse=True):
                try:
                    jobs.append(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
            jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
            return jobs

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            self.setup()
            path = self.jobs_dir / f"{job_id}.json"
            if not path.is_file():
                raise KeyError(job_id)
            return json.loads(path.read_text(encoding="utf-8"))

    def get_logs(self, job_id: str, tail: int = 200) -> list[str]:
        log_path = self.jobs_dir / f"{job_id}.log"
        if not log_path.is_file():
            return []
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-tail:]

    def recent_events(self, limit: int = 80) -> list[dict[str, Any]]:
        if not self.events_file.is_file():
            return []
        lines = self.events_file.read_text(encoding="utf-8", errors="replace").splitlines()
        out = []
        for raw in lines[-limit:]:
            try:
                out.append(json.loads(raw))
            except ValueError:
                continue
        return out

    def start_training(self, request: TrainingRequest, actor: str = "operator", spawn_process: bool = True) -> dict[str, Any]:
        with self._lock:
            self.setup()
            if self.security.get_mode() == "PILOT_MODE":
                raise PermissionError(
                    "El sistema está en PILOT_MODE. Cambia a TRAINING_MODE o entrena en una estación dedicada."
                )
            if self._active_job() is not None:
                raise RuntimeError("Ya existe un entrenamiento en ejecución. Cancélalo o espera a que finalice.")
            if request.enable_augmentation and not request.permit_transform:
                raise DatasetError("Para activar aumento de datos debes confirmar permiso de transformación (permit_transform).")

            # Verify dataset version exists
            version_dir = safe_resolve_under(self.store.root / "versions", request.dataset_version)
            manifest_path = version_dir / "manifest.json"
            if not manifest_path.is_file():
                raise DatasetError(f"La versión de dataset '{request.dataset_version}' no existe.")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not manifest.get("eligible_classes") and not request.allow_technical_smoke_test:
                raise DatasetError(
                    "La versión del dataset no tiene denominaciones elegibles (mínimo 5 train, 1 val, 1 test por clase)."
                )

            base_model_path = self._resolve_base_model(request.base_model)

            # Validate hardware budget
            hw = detect_hardware(self.registry.root)
            ok_budget, messages, budget_info = validate_resource_budget(
                hw, request.device, request.imgsz, request.batch_size, request.base_model
            )
            if not ok_budget:
                raise DatasetError("Recursos insuficientes: " + " ".join(budget_info["errors"]))

            job_id = f"job-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}"
            job_file = self.jobs_dir / f"{job_id}.json"
            log_file = self.jobs_dir / f"{job_id}.log"
            cancel_file = self.jobs_dir / f"{job_id}.cancel"

            config_dict = request.model_dump()
            config_dict["base_model_path"] = str(base_model_path)
            config_dict["device"] = budget_info["resolved_device"]
            config_dict["batch_size"] = budget_info["resolved_batch_size"]

            job_state = {
                "job_id": job_id,
                "status": "QUEUED",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "started_at": None,
                "completed_at": None,
                "pid": None,
                "current_epoch": 0,
                "total_epochs": request.epochs,
                "progress_pct": 0.0,
                "elapsed_seconds": 0.0,
                "eta_seconds": None,
                "epoch_history": [],
                "last_checkpoint": request.resume_checkpoint,
                "model_id": None,
                "metrics": None,
                "error": None,
                "warnings": budget_info["warnings"],
                "model_root": str(self.registry.root),
                "dataset_root": str(self.store.root),
                "events_file": str(self.events_file),
                "log_file": str(log_file),
                "cancel_file": str(cancel_file),
                "config": config_dict,
            }
            atomic(job_file, json.dumps(job_state, indent=2, ensure_ascii=False).encode("utf-8"))
            self.emit_event(
                "training_queued",
                job_id=job_id,
                dataset_version=request.dataset_version,
                base_model=request.base_model,
                device=config_dict["device"],
            )
            self.security.record_audit("training_queued", actor=actor, details={"job_id": job_id, "dataset_version": request.dataset_version})

            if spawn_process:
                cmd = [sys.executable, "-m", "app.ml.worker", "--job-file", str(job_file)]
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(Path(__file__).resolve().parents[2]),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                self._processes[job_id] = proc
                job_state["pid"] = proc.pid
                atomic(job_file, json.dumps(job_state, indent=2, ensure_ascii=False).encode("utf-8"))
            return job_state

    def cancel_training(self, job_id: str, actor: str = "operator") -> dict[str, Any]:
        with self._lock:
            job = self.get_job(job_id)
            if job.get("status") not in ("QUEUED", "RUNNING"):
                return job
            cancel_file = Path(job["cancel_file"])
            cancel_file.write_text("cancel", encoding="utf-8")
            proc = self._processes.get(job_id)
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
            job["status"] = "CANCELLED"
            job["error"] = "Cancelado por el usuario."
            job["completed_at"] = datetime.now(timezone.utc).isoformat()
            atomic(self.jobs_dir / f"{job_id}.json", json.dumps(job, indent=2, ensure_ascii=False).encode("utf-8"))
            self.emit_event("training_cancelled", job_id=job_id, last_checkpoint=job.get("last_checkpoint"))
            self.security.record_audit("training_cancelled", actor=actor, details={"job_id": job_id})
            return job

    def resume_training(self, job_id: str, actor: str = "operator", spawn_process: bool = True) -> dict[str, Any]:
        with self._lock:
            prev = self.get_job(job_id)
            ckpt = prev.get("last_checkpoint")
            if not ckpt or not Path(ckpt).is_file():
                raise DatasetError("No se encontró un checkpoint válido (last.pt) para reanudar este entrenamiento.")
            cfg = dict(prev["config"])
            req = TrainingRequest(
                dataset_version=cfg["dataset_version"],
                base_model=cfg["base_model"],
                epochs=cfg["epochs"],
                batch_size=cfg.get("batch_size"),
                imgsz=cfg["imgsz"],
                lr0=cfg.get("lr0", 0.01),
                optimizer=cfg.get("optimizer", "auto"),
                weight_decay=cfg.get("weight_decay", 0.0005),
                patience=cfg.get("patience", 20),
                workers=cfg.get("workers", 0),
                device=cfg.get("device", "auto"),
                seed=cfg.get("seed", 42),
                amp=cfg.get("amp", True),
                resume_checkpoint=ckpt,
                enable_augmentation=cfg.get("enable_augmentation", False),
                permit_transform=cfg.get("permit_transform", False),
                architecture_mode=cfg.get("architecture_mode", "unified"),
                version_label=cfg.get("version_label"),
                authorized_start=True,
                allow_technical_smoke_test=cfg.get("allow_technical_smoke_test", False),
            )
            return self.start_training(req, actor=actor, spawn_process=spawn_process)
