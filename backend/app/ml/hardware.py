"""Hardware detection and resource budgeting for RCM SmartCash ML training and inference."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import platform
import shutil
from pathlib import Path


@dataclass(frozen=True)
class HardwareInfo:
    cpu_model: str
    cpu_cores_logical: int
    cpu_cores_physical: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    cuda_available: bool
    gpu_count: int
    gpu_name: str | None
    vram_total_gb: float | None
    vram_free_gb: float | None
    pytorch_version: str | None
    ultralytics_version: str | None
    onnx_available: bool
    openvino_available: bool
    recommended_device: str
    recommended_batch_size: int
    recommended_imgsz: int

    def to_dict(self) -> dict:
        return asdict(self)


def _import_version(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return None


def detect_hardware(work_dir: Path | None = None) -> HardwareInfo:
    target = (work_dir or Path.cwd()).resolve()
    while not target.exists() and target.parent != target:
        target = target.parent
    disk_free_gb = round(shutil.disk_usage(str(target)).free / (1024 ** 3), 2)
    logical_cores = os.cpu_count() or 1
    physical_cores = logical_cores
    ram_total_gb = 0.0
    ram_available_gb = 0.0
    try:
        import psutil

        physical_cores = psutil.cpu_count(logical=False) or logical_cores
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024 ** 3), 2)
        ram_available_gb = round(vm.available / (1024 ** 3), 2)
    except Exception:
        pass

    cuda_available = False
    gpu_count = 0
    gpu_name: str | None = None
    vram_total_gb: float | None = None
    vram_free_gb: float | None = None
    pytorch_version = _import_version("torch")
    ultralytics_version = _import_version("ultralytics")
    onnx_available = _import_version("onnx") is not None or _import_version("onnxruntime") is not None
    openvino_available = _import_version("openvino") is not None

    if pytorch_version is not None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            gpu_count = int(torch.cuda.device_count()) if cuda_available else 0
            if cuda_available and gpu_count > 0:
                props = torch.cuda.get_device_properties(0)
                gpu_name = str(props.name)
                vram_total_gb = round(props.total_memory / (1024 ** 3), 2)
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(0)
                    vram_free_gb = round(free_bytes / (1024 ** 3), 2)
                except Exception:
                    vram_free_gb = vram_total_gb
        except Exception:
            cuda_available = False

    if cuda_available and vram_free_gb is not None:
        recommended_device = "cuda:0"
        if vram_free_gb >= 10:
            recommended_batch = 16
            recommended_imgsz = 960
        elif vram_free_gb >= 6:
            recommended_batch = 8
            recommended_imgsz = 640
        else:
            recommended_batch = 4
            recommended_imgsz = 640
    else:
        recommended_device = "cpu"
        recommended_batch = 8 if ram_available_gb >= 12 else (4 if ram_available_gb >= 6 else 2)
        recommended_imgsz = 640

    cpu_model = platform.processor() or platform.machine() or "CPU"
    return HardwareInfo(
        cpu_model=cpu_model,
        cpu_cores_logical=logical_cores,
        cpu_cores_physical=physical_cores,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        disk_free_gb=disk_free_gb,
        cuda_available=cuda_available,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        pytorch_version=pytorch_version,
        ultralytics_version=ultralytics_version,
        onnx_available=onnx_available,
        openvino_available=openvino_available,
        recommended_device=recommended_device,
        recommended_batch_size=recommended_batch,
        recommended_imgsz=recommended_imgsz,
    )


def validate_resource_budget(
    hardware: HardwareInfo,
    device: str,
    imgsz: int,
    batch_size: int | None,
    base_model: str,
) -> tuple[bool, list[str], dict]:
    """Validate whether requested training configuration fits available system resources."""
    warnings: list[str] = []
    errors: list[str] = []

    resolved_device = device
    if device == "auto":
        resolved_device = hardware.recommended_device
    elif device.startswith("cuda") and not hardware.cuda_available:
        errors.append("Se solicitó GPU CUDA pero no se detectó una GPU NVIDIA compatible con CUDA.")

    resolved_batch = batch_size if batch_size is not None else hardware.recommended_batch_size
    model_scale = 1.6 if "11s" in base_model.lower() or "11m" in base_model.lower() else 1.0
    if "11l" in base_model.lower() or "11x" in base_model.lower():
        model_scale = 2.6

    res_factor = (imgsz / 640.0) ** 2
    est_ram_gb = round(1.2 + 0.14 * resolved_batch * res_factor * model_scale, 2)
    est_vram_gb = round(0.9 + 0.22 * resolved_batch * res_factor * model_scale, 2) if resolved_device.startswith("cuda") else 0.0
    min_disk_gb = 1.5

    if hardware.disk_free_gb < min_disk_gb:
        errors.append(f"Espacio insuficiente en disco ({hardware.disk_free_gb} GB libres; se requieren al menos {min_disk_gb} GB).")

    if hardware.ram_available_gb > 0 and est_ram_gb > hardware.ram_available_gb * 0.85:
        errors.append(
            f"La configuración estimada ({est_ram_gb} GB RAM) excede la memoria RAM disponible ({hardware.ram_available_gb} GB)."
        )

    if resolved_device.startswith("cuda") and hardware.vram_free_gb is not None:
        if est_vram_gb > hardware.vram_free_gb * 0.90:
            errors.append(
                f"La configuración estimada ({est_vram_gb} GB VRAM) excede la VRAM libre ({hardware.vram_free_gb} GB)."
            )

    if resolved_device == "cpu" and imgsz >= 960:
        warnings.append(
            f"Resolución {imgsz}px en CPU será significativamente más lenta; considera 640px o hardware con GPU."
        )

    return (
        len(errors) == 0,
        errors + warnings,
        {
            "resolved_device": resolved_device,
            "resolved_batch_size": resolved_batch,
            "estimated_ram_gb": est_ram_gb,
            "estimated_vram_gb": est_vram_gb,
            "errors": errors,
            "warnings": warnings,
        },
    )
