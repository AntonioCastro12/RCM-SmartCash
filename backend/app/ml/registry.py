"""Local Model Registry, versioning, rollback, comparison, export, and external import for RCM SmartCash."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import shutil
from threading import RLock
from typing import Any, Literal
from uuid import uuid4
from zipfile import ZipFile

from ..cash.store import CLASSES, MODEL_ROOT, atomic
from .security import SecurityConfig, file_sha256, safe_resolve_under, validate_zip_archive

ModelState = Literal[
    "TRAINING",
    "TRAINING_FAILED",
    "CANDIDATE",
    "VALIDATED",
    "APPROVED",
    "ACTIVE",
    "ARCHIVED",
    "REJECTED",
]

REGISTRY_DIRS = ("active", "candidates", "archived", "checkpoints", "reports", "jobs")


class RegistryError(Exception):
    pass


class ModelRegistry:
    """Manages versioned cash detection models under models/cash/."""

    def __init__(self, root: Path = MODEL_ROOT):
        self.root = root
        self.registry_path = root / "registry.json"
        self.active_manifest_path = root / "active.json"
        self.security = SecurityConfig(root)
        self._lock = RLock()

    def setup(self) -> None:
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            for sub in REGISTRY_DIRS:
                (self.root / sub).mkdir(parents=True, exist_ok=True)
            if not self.registry_path.is_file():
                atomic(
                    self.registry_path,
                    json.dumps({"active_model_id": None, "models": []}, indent=2).encode("utf-8"),
                )

    def _load(self) -> dict[str, Any]:
        self.setup()
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if "models" not in data:
                data["models"] = []
            return data
        except (OSError, ValueError):
            return {"active_model_id": None, "models": []}

    def _save(self, data: dict[str, Any]) -> None:
        atomic(self.registry_path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            data = self._load()
            return sorted(data["models"], key=lambda m: m.get("trained_at", ""), reverse=True)

    def get_model(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            for item in data["models"]:
                if item["model_id"] == model_id:
                    return item
            raise KeyError(model_id)

    def get_active(self) -> dict[str, Any] | None:
        with self._lock:
            data = self._load()
            active_id = data.get("active_model_id")
            if not active_id:
                return None
            for item in data["models"]:
                if item["model_id"] == active_id and item.get("status") == "ACTIVE":
                    return item
            return None

    def register_model(
        self,
        *,
        version: str,
        base_model: str,
        architecture: str,
        dataset_version: str,
        supported_classes: list[str],
        training_params: dict[str, Any],
        metrics: dict[str, Any],
        weights_path: Path | None,
        license_name: str,
        source: str,
        status: ModelState = "CANDIDATE",
        cpu_compatible: bool = True,
        gpu_compatible: bool = True,
        is_technical_smoke_test: bool = False,
        model_id: str | None = None,
        per_class_thresholds: dict[str, float] | None = None,
        exports: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            data = self._load()
            mid = model_id or f"mdl-{uuid4().hex[:10]}"
            sha = ""
            rel_weights = ""
            if weights_path is not None and weights_path.is_file():
                dest_dir = self.root / "candidates" / mid
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_file = dest_dir / weights_path.name
                if weights_path.resolve() != dest_file.resolve():
                    shutil.copy2(weights_path, dest_file)
                sha = file_sha256(dest_file)
                rel_weights = dest_file.relative_to(self.root).as_posix()

            pending_classes = [cid for cid in CLASSES if cid not in supported_classes]
            thresholds = per_class_thresholds or {cid: 0.35 for cid in supported_classes}

            record: dict[str, Any] = {
                "model_id": mid,
                "version": version,
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "base_model": base_model,
                "architecture": architecture,
                "dataset_version": dataset_version,
                "supported_classes": list(supported_classes),
                "pending_classes": pending_classes,
                "training_params": training_params,
                "metrics": metrics,
                "sha256": sha,
                "license": license_name,
                "source": source,
                "status": status,
                "weights_path": rel_weights,
                "exports": exports or {},
                "cpu_compatible": cpu_compatible,
                "gpu_compatible": gpu_compatible,
                "per_class_thresholds": thresholds,
                "is_technical_smoke_test": is_technical_smoke_test,
            }
            data["models"] = [m for m in data["models"] if m["model_id"] != mid]
            data["models"].append(record)
            self._save(data)
            self.security.record_audit("model_registered", details={"model_id": mid, "version": version, "status": status})
            return record

    def update_status(self, model_id: str, new_status: ModelState, actor: str = "admin", reason: str = "") -> dict[str, Any]:
        with self._lock:
            data = self._load()
            target = next((m for m in data["models"] if m["model_id"] == model_id), None)
            if target is None:
                raise KeyError(model_id)
            if new_status == "ACTIVE":
                raise RegistryError("Usa activate_model() para activar un modelo aprobado.")
            if new_status == "APPROVED" and target["status"] not in ("CANDIDATE", "VALIDATED", "ARCHIVED"):
                raise RegistryError(f"No se puede aprobar un modelo en estado {target['status']}.")
            if target["status"] == "ACTIVE" and new_status == "REJECTED":
                raise RegistryError("No se puede rechazar el modelo activo; realiza un rollback primero.")
            target["status"] = new_status
            if reason:
                target["status_reason"] = reason
            self._save(data)
            self.security.record_audit("model_status_changed", actor=actor, details={"model_id": model_id, "status": new_status, "reason": reason})
            return target

    def approve_model(self, model_id: str, actor: str = "admin") -> dict[str, Any]:
        return self.update_status(model_id, "APPROVED", actor=actor)

    def reject_model(self, model_id: str, actor: str = "admin", reason: str = "") -> dict[str, Any]:
        return self.update_status(model_id, "REJECTED", actor=actor, reason=reason)

    def activate_model(self, model_id: str, actor: str = "admin") -> dict[str, Any]:
        """Activate an APPROVED (or ARCHIVED for rollback) model after verifying its SHA-256 hash."""
        with self._lock:
            data = self._load()
            target = next((m for m in data["models"] if m["model_id"] == model_id), None)
            if target is None:
                raise KeyError(model_id)
            if target["status"] not in ("APPROVED", "ARCHIVED", "ACTIVE"):
                raise RegistryError(
                    f"Solo se pueden activar modelos APPROVED o ARCHIVED (estado actual: {target['status']})."
                )
            if not target.get("weights_path"):
                raise RegistryError("El modelo no tiene un archivo de pesos válido.")
            weights_file = safe_resolve_under(self.root, target["weights_path"])
            if not weights_file.is_file():
                raise RegistryError("El archivo de pesos del modelo no existe en disco.")
            actual_hash = file_sha256(weights_file)
            if target.get("sha256") and actual_hash != target["sha256"]:
                raise RegistryError("Verificación SHA-256 fallida: los pesos del modelo fueron modificados o están corruptos.")

            # Archive previously active model
            previous_active_id = data.get("active_model_id")
            if previous_active_id and previous_active_id != model_id:
                for item in data["models"]:
                    if item["model_id"] == previous_active_id and item["status"] == "ACTIVE":
                        item["status"] = "ARCHIVED"
                        item["archived_at"] = datetime.now(timezone.utc).isoformat()

            # Copy active weights into active/ directory
            active_dir = self.root / "active"
            active_dir.mkdir(parents=True, exist_ok=True)
            active_copy = active_dir / f"{model_id}{weights_file.suffix}"
            shutil.copy2(weights_file, active_copy)

            target["status"] = "ACTIVE"
            target["activated_at"] = datetime.now(timezone.utc).isoformat()
            data["active_model_id"] = model_id
            self._save(data)

            # Sync active.json for CashRecognitionService compatibility
            active_manifest = {
                "model_id": model_id,
                "version": target["version"],
                "weights": active_copy.relative_to(self.root).as_posix(),
                "sha256": actual_hash,
                "source": target.get("source", "RCM SmartCash Local Training"),
                "license": target.get("license", "Local"),
                "authorized": True,
                "trained_classes": target["supported_classes"],
                "per_class_thresholds": target.get("per_class_thresholds", {}),
                "exports": target.get("exports", {}),
            }
            atomic(self.active_manifest_path, json.dumps(active_manifest, indent=2, ensure_ascii=False).encode("utf-8"))
            self.security.record_audit("model_activated", actor=actor, details={"model_id": model_id, "previous_active_id": previous_active_id})
            return target

    def rollback(self, target_model_id: str | None = None, actor: str = "admin") -> dict[str, Any]:
        """Rollback active model to a specific archived/approved version or the most recently archived version."""
        with self._lock:
            data = self._load()
            active_id = data.get("active_model_id")
            if target_model_id:
                candidate = next((m for m in data["models"] if m["model_id"] == target_model_id), None)
                if candidate is None:
                    raise KeyError(target_model_id)
                if candidate["status"] not in ("ARCHIVED", "APPROVED"):
                    raise RegistryError("El modelo objetivo para rollback debe estar ARCHIVED o APPROVED.")
            else:
                archived = [
                    m for m in data["models"]
                    if m["model_id"] != active_id and m["status"] in ("ARCHIVED", "APPROVED") and m.get("weights_path")
                ]
                if not archived:
                    raise RegistryError("No existe una versión anterior aprobada o archivada para hacer rollback.")
                archived.sort(key=lambda m: m.get("archived_at") or m.get("trained_at", ""), reverse=True)
                candidate = archived[0]
            result = self.activate_model(candidate["model_id"], actor=actor)
            self.security.record_audit("model_rollback_completed", actor=actor, details={"restored_model_id": candidate["model_id"]})
            return result

    def update_thresholds(self, model_id: str, thresholds: dict[str, float], actor: str = "admin") -> dict[str, Any]:
        with self._lock:
            data = self._load()
            target = next((m for m in data["models"] if m["model_id"] == model_id), None)
            if target is None:
                raise KeyError(model_id)
            clean: dict[str, float] = {}
            for cid, value in thresholds.items():
                if cid not in CLASSES:
                    raise RegistryError(f"Clase inválida: {cid}")
                if not (0.05 <= float(value) <= 0.99):
                    raise RegistryError(f"Umbral fuera de rango (0.05-0.99) para {cid}.")
                clean[cid] = round(float(value), 3)
            target["per_class_thresholds"] = {**target.get("per_class_thresholds", {}), **clean}
            self._save(data)
            if data.get("active_model_id") == model_id and self.active_manifest_path.is_file():
                manifest = json.loads(self.active_manifest_path.read_text(encoding="utf-8"))
                manifest["per_class_thresholds"] = target["per_class_thresholds"]
                atomic(self.active_manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"))
            self.security.record_audit("model_thresholds_updated", actor=actor, details={"model_id": model_id, "thresholds": clean})
            return target

    def compare_models(self, model_ids: list[str]) -> dict[str, Any]:
        if len(model_ids) < 2:
            raise RegistryError("Selecciona al menos dos modelos para comparar.")
        models = [self.get_model(mid) for mid in model_ids]
        summary = []
        for m in models:
            metrics = m.get("metrics") or {}
            summary.append({
                "model_id": m["model_id"],
                "version": m["version"],
                "status": m["status"],
                "base_model": m["base_model"],
                "dataset_version": m["dataset_version"],
                "trained_at": m["trained_at"],
                "supported_classes_count": len(m.get("supported_classes", [])),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "map50": metrics.get("map50"),
                "map50_95": metrics.get("map50_95"),
                "inference_ms": metrics.get("inference_ms"),
                "fps": metrics.get("fps"),
                "per_class": metrics.get("per_class", {}),
            })
        return {"compared": summary}

    def export_model(self, model_id: str, fmt: Literal["onnx", "openvino", "tensorrt"], imgsz: int = 640, half: bool = False, int8: bool = False) -> dict[str, Any]:
        """Export a registered PyTorch model to ONNX, OpenVINO, or TensorRT and record metadata."""
        model_rec = self.get_model(model_id)
        if not model_rec.get("weights_path"):
            raise RegistryError("El modelo no cuenta con pesos PyTorch para exportar.")
        weights_file = safe_resolve_under(self.root, model_rec["weights_path"])
        if not weights_file.is_file():
            raise RegistryError("Archivo de pesos no encontrado.")
        if fmt == "tensorrt":
            import torch
            if not torch.cuda.is_available():
                raise RegistryError("TensorRT requiere una GPU NVIDIA compatible con CUDA.")
        if fmt == "openvino":
            try:
                import openvino  # noqa: F401
            except ImportError as exc:
                raise RegistryError("OpenVINO no está instalado en este entorno.") from exc

        from ultralytics import YOLO

        yolo = YOLO(str(weights_file))
        export_kwargs: dict[str, Any] = {"format": fmt, "imgsz": imgsz}
        if half and fmt in ("onnx", "tensorrt", "openvino"):
            export_kwargs["half"] = True
        if int8 and fmt in ("openvino", "tensorrt"):
            export_kwargs["int8"] = True

        exported_path = Path(yolo.export(**export_kwargs))
        rel_export = exported_path.resolve().relative_to(self.root.resolve()).as_posix() if exported_path.resolve().is_relative_to(self.root.resolve()) else str(exported_path)
        sha = file_sha256(exported_path) if exported_path.is_file() else ""

        with self._lock:
            data = self._load()
            target = next(m for m in data["models"] if m["model_id"] == model_id)
            target.setdefault("exports", {})[fmt] = {
                "path": rel_export,
                "sha256": sha,
                "imgsz": imgsz,
                "half": half,
                "int8": int8,
                "exported_at": datetime.now(timezone.utc).isoformat(),
            }
            self._save(data)
        self.security.record_audit("model_exported", details={"model_id": model_id, "format": fmt, "path": rel_export})
        return target

    def import_external_model(self, payload: bytes, actor: str = "admin") -> dict[str, Any]:
        """Import a pre-trained model ZIP bundle from an external training workstation.
        Requires manifest.json with version, license, source, sha256, supported_classes, and a .pt or .onnx weights file.
        Imported models start in CANDIDATE state (never auto-activated).
        """
        try:
            with ZipFile(BytesIO(payload)) as archive:
                validate_zip_archive(archive)
                names = set(archive.namelist())
                if "manifest.json" not in names:
                    raise RegistryError("El paquete del modelo debe incluir manifest.json.")
                manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
                required_fields = ("version", "license", "source", "sha256", "supported_classes", "weights_filename")
                for field in required_fields:
                    if not manifest.get(field):
                        raise RegistryError(f"Falta el campo obligatorio '{field}' en manifest.json.")
                weights_name = Path(str(manifest["weights_filename"])).name
                if weights_name not in names:
                    raise RegistryError(f"No se encontró el archivo de pesos '{weights_name}' dentro del ZIP.")
                if Path(weights_name).suffix.lower() not in (".pt", ".onnx"):
                    raise RegistryError("Solo se admiten pesos .pt o .onnx en paquetes importados.")
                supported = [c for c in manifest["supported_classes"] if c in CLASSES]
                if not supported:
                    raise RegistryError("El modelo importado no declara clases válidas del catálogo monetario.")

                mid = f"mdl-ext-{uuid4().hex[:8]}"
                dest_dir = self.root / "candidates" / mid
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_file = dest_dir / weights_name
                dest_file.write_bytes(archive.read(weights_name))

                actual_sha = file_sha256(dest_file)
                if actual_sha != str(manifest["sha256"]).strip().lower():
                    dest_file.unlink(missing_ok=True)
                    raise RegistryError("El hash SHA-256 del archivo de pesos no coincide con manifest.json.")

                return self.register_model(
                    model_id=mid,
                    version=str(manifest["version"]),
                    base_model=str(manifest.get("base_model", "external")),
                    architecture=str(manifest.get("architecture", "yolo")),
                    dataset_version=str(manifest.get("dataset_version", "external")),
                    supported_classes=supported,
                    training_params=manifest.get("training_params", {}),
                    metrics=manifest.get("metrics", {}),
                    weights_path=dest_file,
                    license_name=str(manifest["license"]),
                    source=str(manifest["source"]),
                    status="CANDIDATE",
                    cpu_compatible=bool(manifest.get("cpu_compatible", True)),
                    gpu_compatible=bool(manifest.get("gpu_compatible", True)),
                )
        except RegistryError:
            raise
        except Exception as exc:
            raise RegistryError(f"No se pudo importar el modelo externo: {exc}") from exc
