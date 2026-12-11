"""Security, operation mode, retention policy, and audit logging for RCM SmartCash ML."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import hmac
import json
from os import environ
from pathlib import Path
from typing import Literal
from zipfile import ZipFile

from fastapi import Header, HTTPException

OperationMode = Literal["PILOT_MODE", "TRAINING_MODE"]

DEFAULT_RETENTION_DAYS = 30
MAX_ZIP_ENTRIES = 5000
MAX_ZIP_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MB


class SecurityConfig:
    def __init__(self, model_root: Path):
        self.model_root = model_root
        self.config_path = model_root / "security_config.json"
        self.audit_log_path = model_root / "audit.jsonl"

    def _load(self) -> dict:
        if self.config_path.is_file():
            try:
                return json.loads(self.config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        env_mode = environ.get("RCM_OPERATION_MODE", "TRAINING_MODE").strip().upper()
        mode: OperationMode = "PILOT_MODE" if env_mode == "PILOT_MODE" else "TRAINING_MODE"
        return {
            "operation_mode": mode,
            "retention_days": int(environ.get("RCM_RETENTION_DAYS", str(DEFAULT_RETENTION_DAYS))),
            "store_customer_frames": False,
        }

    def get_config(self) -> dict:
        return self._load()

    def get_mode(self) -> OperationMode:
        val = self._load().get("operation_mode", "TRAINING_MODE")
        return "PILOT_MODE" if val == "PILOT_MODE" else "TRAINING_MODE"

    def set_config(self, operation_mode: OperationMode | None = None, retention_days: int | None = None, actor: str = "admin") -> dict:
        data = self._load()
        if operation_mode is not None:
            data["operation_mode"] = operation_mode
        if retention_days is not None:
            if retention_days < 1 or retention_days > 3650:
                raise ValueError("La política de retención debe estar entre 1 y 3650 días.")
            data["retention_days"] = retention_days
        self.model_root.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.record_audit("security_config_updated", actor=actor, details=data)
        return data

    def record_audit(self, action: str, actor: str = "system", details: dict | None = None) -> dict:
        self.model_root.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "actor": actor,
            "details": details or {},
        }
        with self.audit_log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def recent_audit(self, limit: int = 100) -> list[dict]:
        if not self.audit_log_path.is_file():
            return []
        lines = self.audit_log_path.read_text(encoding="utf-8").splitlines()
        out = []
        for raw in lines[-limit:]:
            try:
                out.append(json.loads(raw))
            except ValueError:
                continue
        return list(reversed(out))


def require_ml_access(
    x_rcm_token: str | None = Header(default=None, alias="X-RCM-Token"),
    x_rcm_role: str | None = Header(default=None, alias="X-RCM-Role"),
) -> str:
    """Protect ML endpoints. If RCM_ML_TOKEN is configured, require matching token."""
    expected = environ.get("RCM_ML_TOKEN", "").strip()
    if expected:
        if not x_rcm_token or not hmac.compare_digest(x_rcm_token, expected):
            raise HTTPException(status_code=401, detail="Token de acceso ML inválido o faltante.")
    return (x_rcm_role or "operator").strip().lower()


def require_admin_access(
    x_rcm_admin_token: str | None = Header(default=None, alias="X-RCM-Admin-Token"),
    x_rcm_role: str | None = Header(default=None, alias="X-RCM-Role"),
) -> str:
    """Restrict sensitive actions (model activation, rollback, mode switch, import) to administrators."""
    expected_admin = environ.get("RCM_ADMIN_TOKEN", "").strip()
    role = (x_rcm_role or "").strip().lower()
    if expected_admin:
        if not x_rcm_admin_token or not hmac.compare_digest(x_rcm_admin_token, expected_admin):
            raise HTTPException(status_code=403, detail="Esta acción requiere autorización de administrador.")
        return "admin"
    if role and role != "admin":
        raise HTTPException(status_code=403, detail="Solo un administrador puede ejecutar esta operación.")
    return "admin"


def safe_resolve_under(base: Path, relative: str) -> Path:
    """Prevent path traversal outside base directory."""
    if not relative or "\x00" in relative:
        raise ValueError("Ruta de archivo inválida.")
    resolved_base = base.resolve()
    candidate = (resolved_base / relative).resolve()
    if not candidate.is_relative_to(resolved_base):
        raise ValueError("Acceso denegado: intento de path traversal detectado.")
    return candidate


def validate_zip_archive(archive: ZipFile) -> None:
    """Validate ZIP entries against path traversal and zip bombs."""
    infos = archive.infolist()
    if len(infos) > MAX_ZIP_ENTRIES:
        raise ValueError(f"El archivo ZIP excede el máximo permitido de {MAX_ZIP_ENTRIES} entradas.")
    total_size = 0
    for info in infos:
        name = info.filename.replace("\\", "/")
        if name.startswith("/") or ".." in Path(name).parts or ":" in name:
            raise ValueError(f"Entrada ZIP insegura detectada: {info.filename}")
        total_size += info.file_size
        if total_size > MAX_ZIP_UNCOMPRESSED_BYTES:
            raise ValueError("El archivo ZIP descomprimido excede el límite permitido (512 MB).")


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
