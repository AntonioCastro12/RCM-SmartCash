"""Real model evaluation metrics, confusion pair analysis, negative FP rate, and runtime profiling."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

CRITICAL_CONFUSION_PAIRS = [
    ("banknote_20", "banknote_50"),
    ("coin_1", "coin_2"),
    ("coin_1", "coin_5"),
    ("coin_2", "coin_5"),
    ("coin_10", "coin_20"),
]


def _safe_float(val: Any) -> float:
    try:
        f = float(val)
        return 0.0 if (np.isnan(f) or np.isinf(f)) else round(f, 5)
    except Exception:
        return 0.0


def evaluate_yolo_model(
    weights_path: Path,
    data_yaml_path: Path,
    split: str = "test",
    imgsz: int = 640,
    device: str = "cpu",
    output_dir: Path | None = None,
    test_images_dir: Path | None = None,
    test_labels_dir: Path | None = None,
) -> dict[str, Any]:
    """Run real Ultralytics validation and runtime benchmark on a trained model."""
    import psutil
    import torch
    from ultralytics import YOLO

    proc = psutil.Process()
    ram_before_mb = proc.memory_info().rss / (1024 ** 2)
    model = YOLO(str(weights_path))

    val_kwargs: dict[str, Any] = {
        "data": str(data_yaml_path),
        "split": split,
        "imgsz": imgsz,
        "device": device,
        "plots": output_dir is not None,
        "verbose": False,
    }
    if output_dir is not None:
        val_kwargs["project"] = str(output_dir.parent)
        val_kwargs["name"] = output_dir.name
        val_kwargs["exist_ok"] = True

    metrics = model.val(**val_kwargs)
    box = metrics.box
    results = metrics.results_dict or {}

    precision = _safe_float(results.get("metrics/precision(B)", getattr(box, "mp", 0.0)))
    recall = _safe_float(results.get("metrics/recall(B)", getattr(box, "mr", 0.0)))
    f1 = round((2 * precision * recall) / (precision + recall), 5) if (precision + recall) > 0 else 0.0
    map50 = _safe_float(results.get("metrics/mAP50(B)", getattr(box, "map50", 0.0)))
    map50_95 = _safe_float(results.get("metrics/mAP50-95(B)", getattr(box, "map", 0.0)))

    per_class: dict[str, dict[str, float]] = {}
    ap_indices = getattr(box, "ap_class_index", None)
    if ap_indices is not None:
        for idx, cid in enumerate(ap_indices):
            cname = str(model.names[int(cid)])
            p_val = _safe_float(box.p[idx]) if idx < len(box.p) else 0.0
            r_val = _safe_float(box.r[idx]) if idx < len(box.r) else 0.0
            f1_val = round((2 * p_val * r_val) / (p_val + r_val), 5) if (p_val + r_val) > 0 else 0.0
            per_class[cname] = {
                "precision": p_val,
                "recall": r_val,
                "f1": f1_val,
                "map50": _safe_float(box.ap50[idx]) if idx < len(box.ap50) else 0.0,
                "map50_95": _safe_float(box.ap[idx]) if idx < len(box.ap) else 0.0,
            }

    # Confusion matrix & critical pair confusions
    cm_labels: list[str] = []
    cm_matrix: list[list[int]] = []
    critical_confusions: dict[str, int] = {}
    cm_obj = getattr(metrics, "confusion_matrix", None)
    if cm_obj is not None and getattr(cm_obj, "matrix", None) is not None:
        raw_cm = cm_obj.matrix
        n_classes = len(model.names)
        cm_labels = [str(model.names[i]) for i in range(n_classes)] + ["background"]
        cm_matrix = [[int(round(float(v))) for v in row] for row in raw_cm.tolist()]
        name_to_idx = {str(model.names[i]): i for i in range(n_classes)}
        for a, b in CRITICAL_CONFUSION_PAIRS:
            if a in name_to_idx and b in name_to_idx:
                ia, ib = name_to_idx[a], name_to_idx[b]
                if ia < len(cm_matrix) and ib < len(cm_matrix):
                    ab = cm_matrix[ia][ib] + cm_matrix[ib][ia]
                    critical_confusions[f"{a}_vs_{b}"] = int(ab)

    # Runtime latency, FPS, and negative image false-positive evaluation
    inference_times_ms: list[float] = []
    negative_images_evaluated = 0
    negative_false_positives = 0
    if test_images_dir is not None and test_images_dir.is_dir():
        img_files = sorted(
            p for p in test_images_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        )[:30]
        for img_path in img_files:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            t0 = perf_counter()
            preds = model.predict(frame, imgsz=imgsz, conf=0.25, device=device, verbose=False)
            inference_times_ms.append((perf_counter() - t0) * 1000.0)
            if test_labels_dir is not None:
                lbl_file = test_labels_dir / f"{img_path.stem}.txt"
                is_negative = (not lbl_file.is_file()) or (not lbl_file.read_text(encoding="utf-8").strip())
                if is_negative:
                    negative_images_evaluated += 1
                    boxes = preds[0].boxes if preds else None
                    if boxes is not None and len(boxes) > 0:
                        negative_false_positives += 1

    avg_ms = round(sum(inference_times_ms) / len(inference_times_ms), 2) if inference_times_ms else None
    fps = round(1000.0 / avg_ms, 2) if avg_ms and avg_ms > 0 else None
    ram_after_mb = round(proc.memory_info().rss / (1024 ** 2), 1)
    vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        if torch.cuda.is_available() and str(device).startswith("cuda")
        else None
    )

    return {
        "split": split,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": map50,
        "map50_95": map50_95,
        "per_class": per_class,
        "confusion_matrix": {"labels": cm_labels, "matrix": cm_matrix},
        "critical_confusions": critical_confusions,
        "negative_images_evaluated": negative_images_evaluated,
        "negative_false_positives": negative_false_positives,
        "negative_fp_rate": round(negative_false_positives / negative_images_evaluated, 4)
        if negative_images_evaluated > 0
        else None,
        "inference_ms": avg_ms,
        "fps": fps,
        "ram_mb": ram_after_mb,
        "ram_delta_mb": round(max(0.0, ram_after_mb - ram_before_mb), 1),
        "vram_mb": vram_mb,
        "raw_results": {k: _safe_float(v) for k, v in results.items()},
    }
