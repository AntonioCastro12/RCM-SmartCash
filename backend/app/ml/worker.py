"""Independent out-of-process training worker for RCM SmartCash Phase 6.
Launched by TrainingManager via subprocess so FastAPI is never blocked.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import Any

# Ensure backend/ is importable when executed as python -m app.ml.worker
BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import cv2

from app.cash.events import event
from app.cash.store import CATALOG, CLASSES, DatasetStore, atomic, encode, yolo_lines
from app.ml.augmentation import augment_cash_sample
from app.ml.evaluation import evaluate_yolo_model
from app.ml.registry import ModelRegistry

CATALOG_BY_ID = {entry["id"]: entry for entry in CATALOG}


class TrainingCancelled(Exception):
    pass


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"[{ts}] {message}\n")


def _save_job(job_file: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic(job_file, json.dumps(state, indent=2, ensure_ascii=False).encode("utf-8"))


def run_worker(job_file: Path) -> int:
    job = json.loads(job_file.read_text(encoding="utf-8"))
    job_id: str = job["job_id"]
    model_root = Path(job["model_root"])
    dataset_root = Path(job["dataset_root"])
    events_file = Path(job["events_file"])
    log_file = Path(job["log_file"])
    cancel_file = Path(job["cancel_file"])
    config = job["config"]

    registry = ModelRegistry(model_root)
    registry.setup()
    store = DatasetStore(dataset_root)

    def emit(event_type: str, **fields: Any) -> None:
        _append_jsonl(events_file, event(event_type, job_id=job_id, **fields))

    def log_msg(msg: str) -> None:
        _append_log(log_file, msg)

    started_at = perf_counter()
    job["status"] = "RUNNING"
    job["started_at"] = datetime.now(timezone.utc).isoformat()
    _save_job(job_file, job)

    try:
        import torch
        from ultralytics import YOLO

        version_id = config["dataset_version"]
        version_dir = dataset_root / "versions" / version_id
        manifest_path = version_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"No se encontró la versión de dataset '{version_id}'.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        arch_mode = config.get("architecture_mode", "unified")
        eligible = list(manifest.get("eligible_classes", []))
        if arch_mode == "banknotes_only":
            eligible = [c for c in eligible if CATALOG_BY_ID.get(c, {}).get("kind") == "banknote"]
        elif arch_mode == "coins_only":
            eligible = [c for c in eligible if CATALOG_BY_ID.get(c, {}).get("kind") == "coin"]

        if not eligible and not config.get("allow_technical_smoke_test", False):
            raise ValueError("No hay clases elegibles en esta versión del dataset para entrenar.")

        work_dir = model_root / "checkpoints" / job_id
        work_dir.mkdir(parents=True, exist_ok=True)

        # Build isolated training dataset copy if augmentation is enabled
        data_yaml = version_dir / "data.yaml"
        if config.get("enable_augmentation") and config.get("permit_transform"):
            aug_root = work_dir / "dataset_aug"
            if not aug_root.exists():
                for sp in ("train", "val", "test"):
                    shutil.copytree(version_dir / "images" / sp, aug_root / "images" / sp, dirs_exist_ok=True)
                    shutil.copytree(version_dir / "labels" / sp, aug_root / "labels" / sp, dirs_exist_ok=True)
                # Augment ONLY train split
                train_samples = {
                    str(s.id): s for s in store.all() if store.exportable(s)
                }
                aug_count = 0
                for img_file in sorted((aug_root / "images" / "train").glob("*.png")):
                    sample = train_samples.get(img_file.stem)
                    if sample is None:
                        continue
                    frame = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    aug_img, aug_labels = augment_cash_sample(
                        frame, sample.annotations, seed=(int(config.get("seed", 42)) + aug_count) % 65535
                    )
                    if aug_labels or not sample.annotations:
                        (aug_root / "images" / "train" / f"{sample.id}-aug.png").write_bytes(encode(aug_img))
                        (aug_root / "labels" / "train" / f"{sample.id}-aug.txt").write_text(
                            yolo_lines(sample.model_copy(update={"annotations": aug_labels})),
                            encoding="utf-8",
                        )
                        aug_count += 1
                data_yaml = aug_root / "data.yaml"
                data_yaml.write_text(store.data_yaml(aug_root.as_posix()), encoding="utf-8")
                log_msg(f"Aumento de datos aplicado solo al conjunto de entrenamiento ({aug_count} muestras aumentadas).")

        # Resolve device & model
        req_device = str(config.get("device", "auto"))
        if req_device == "auto":
            device: int | str = 0 if torch.cuda.is_available() else "cpu"
        elif req_device.startswith("cuda") and torch.cuda.is_available():
            device = req_device
        else:
            device = "cpu"

        resume_ckpt = config.get("resume_checkpoint")
        if resume_ckpt and Path(resume_ckpt).is_file():
            model_source = str(Path(resume_ckpt).resolve())
            resume_flag = True
            log_msg(f"Reanudando entrenamiento desde checkpoint: {model_source}")
        else:
            model_source = str(Path(config["base_model_path"]).resolve())
            resume_flag = False
            log_msg(f"Iniciando transfer learning con modelo base: {model_source}")

        epochs = int(config.get("epochs", 100))
        batch_size = int(config.get("batch_size", 8))
        imgsz = int(config.get("imgsz", 640))
        patience = int(config.get("patience", 20))
        lr0 = float(config.get("lr0", 0.01))
        optimizer = str(config.get("optimizer", "auto"))
        weight_decay = float(config.get("weight_decay", 0.0005))
        workers = int(config.get("workers", 0))
        seed = int(config.get("seed", 42))
        amp = bool(config.get("amp", True)) and str(device) != "cpu"

        emit(
            "training_started",
            base_model=config.get("base_model"),
            dataset_version=version_id,
            device=str(device),
            epochs=epochs,
            imgsz=imgsz,
            batch_size=batch_size,
            eligible_classes=eligible,
        )
        log_msg(f"Entrenamiento iniciado: epochs={epochs}, batch={batch_size}, imgsz={imgsz}, device={device}, amp={amp}")

        model = YOLO(model_source)
        history: list[dict[str, Any]] = list(job.get("epoch_history", []))

        def on_fit_epoch_end(trainer: Any) -> None:
            current_epoch = int(trainer.epoch) + 1
            elapsed = perf_counter() - started_at
            avg_per_epoch = elapsed / max(1, current_epoch)
            eta = max(0.0, avg_per_epoch * (epochs - current_epoch))

            raw_metrics = {}
            for k, v in (getattr(trainer, "metrics", None) or {}).items():
                try:
                    raw_metrics[str(k)] = round(float(v), 5)
                except Exception:
                    pass

            loss_items = getattr(trainer, "tloss", None)
            train_loss = None
            if loss_items is not None:
                try:
                    vals = [float(x) for x in loss_items.tolist()] if hasattr(loss_items, "tolist") else [float(loss_items)]
                    train_loss = round(sum(vals), 5)
                except Exception:
                    pass

            epoch_record = {
                "epoch": current_epoch,
                "total_epochs": epochs,
                "elapsed_seconds": round(elapsed, 2),
                "eta_seconds": round(eta, 2),
                "train_loss": train_loss,
                "val_box_loss": raw_metrics.get("val/box_loss"),
                "val_cls_loss": raw_metrics.get("val/cls_loss"),
                "precision": raw_metrics.get("metrics/precision(B)"),
                "recall": raw_metrics.get("metrics/recall(B)"),
                "map50": raw_metrics.get("metrics/mAP50(B)"),
                "map50_95": raw_metrics.get("metrics/mAP50-95(B)"),
            }
            history.append(epoch_record)
            progress_pct = round(min(100.0, (current_epoch / max(1, epochs)) * 100.0), 1)

            last_pt = Path(trainer.save_dir) / "weights" / "last.pt"
            ckpt_path = str(last_pt) if last_pt.is_file() else job.get("last_checkpoint")

            job["current_epoch"] = current_epoch
            job["progress_pct"] = progress_pct
            job["elapsed_seconds"] = round(elapsed, 2)
            job["eta_seconds"] = round(eta, 2)
            job["epoch_history"] = history
            job["last_checkpoint"] = ckpt_path
            _save_job(job_file, job)

            emit("training_epoch_completed", **epoch_record)
            emit("training_progress", progress_pct=progress_pct, current_epoch=current_epoch, total_epochs=epochs, eta_seconds=round(eta, 2))
            if ckpt_path:
                emit("training_checkpoint_saved", checkpoint=ckpt_path, epoch=current_epoch)
            log_msg(
                f"Epoch {current_epoch}/{epochs} ({progress_pct}%) | mAP50={epoch_record['map50']} | P={epoch_record['precision']} | R={epoch_record['recall']}"
            )

            if cancel_file.is_file():
                log_msg("Señal de cancelación recibida. Deteniendo entrenamiento con checkpoint guardado.")
                raise TrainingCancelled("Entrenamiento cancelado por el usuario.")

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

        train_kwargs: dict[str, Any] = {
            "data": str(data_yaml),
            "epochs": epochs,
            "batch": batch_size,
            "imgsz": imgsz,
            "patience": patience,
            "lr0": lr0,
            "optimizer": optimizer,
            "weight_decay": weight_decay,
            "workers": workers,
            "device": device,
            "seed": seed,
            "amp": amp,
            "project": str(work_dir),
            "name": "run",
            "exist_ok": True,
            "plots": True,
            "verbose": False,
        }
        if resume_flag:
            train_kwargs["resume"] = True

        model.train(**train_kwargs)

        run_dir = work_dir / "run"
        best_pt = run_dir / "weights" / "best.pt"
        last_pt = run_dir / "weights" / "last.pt"
        chosen_weights = best_pt if best_pt.is_file() else last_pt
        if not chosen_weights.is_file():
            raise RuntimeError("El entrenamiento finalizó sin generar pesos best.pt ni last.pt.")

        # Evaluate on independent test split
        log_msg("Evaluando modelo resultante sobre el conjunto de prueba independiente...")
        eval_dir = model_root / "reports" / job_id
        eval_metrics = evaluate_yolo_model(
            weights_path=chosen_weights,
            data_yaml_path=data_yaml,
            split="test",
            imgsz=imgsz,
            device=str(device),
            output_dir=eval_dir,
            test_images_dir=version_dir / "images" / "test",
            test_labels_dir=version_dir / "labels" / "test",
        )
        eval_metrics["epoch_history"] = history
        atomic(eval_dir / "evaluation_report.json", json.dumps(eval_metrics, indent=2, ensure_ascii=False).encode("utf-8"))
        emit("model_evaluation_completed", metrics={k: v for k, v in eval_metrics.items() if k != "epoch_history"})

        # Register as CANDIDATE (never auto-activated)
        model_version = config.get("version_label") or f"cash-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        is_smoke = bool(config.get("allow_technical_smoke_test", False))
        registered = registry.register_model(
            version=model_version,
            base_model=str(config.get("base_model", "yolo11n.pt")),
            architecture=f"yolo-{arch_mode}",
            dataset_version=version_id,
            supported_classes=eligible if eligible else list(eval_metrics.get("per_class", {}).keys()),
            training_params={
                "epochs": epochs,
                "batch_size": batch_size,
                "imgsz": imgsz,
                "patience": patience,
                "lr0": lr0,
                "optimizer": optimizer,
                "weight_decay": weight_decay,
                "seed": seed,
                "device": str(device),
                "amp": amp,
                "augmentation": bool(config.get("enable_augmentation")),
            },
            metrics=eval_metrics,
            weights_path=chosen_weights,
            license_name="AGPL-3.0 / Enterprise (Ultralytics YOLO11) + Local Dataset",
            source=f"RCM SmartCash Training Job {job_id}",
            status="CANDIDATE",
            cpu_compatible=True,
            gpu_compatible=True,
            is_technical_smoke_test=is_smoke,
        )

        job["status"] = "COMPLETED"
        job["progress_pct"] = 100.0
        job["eta_seconds"] = 0.0
        job["elapsed_seconds"] = round(perf_counter() - started_at, 2)
        job["completed_at"] = datetime.now(timezone.utc).isoformat()
        job["model_id"] = registered["model_id"]
        job["metrics"] = {k: v for k, v in eval_metrics.items() if k != "epoch_history"}
        _save_job(job_file, job)

        emit("training_completed", model_id=registered["model_id"], version=model_version, metrics=job["metrics"])
        log_msg(f"Entrenamiento completado. Modelo registrado como CANDIDATE: {registered['model_id']}")
        return 0

    except TrainingCancelled as exc:
        job["status"] = "CANCELLED"
        job["error"] = str(exc)
        job["completed_at"] = datetime.now(timezone.utc).isoformat()
        _save_job(job_file, job)
        emit("training_cancelled", last_checkpoint=job.get("last_checkpoint"))
        log_msg("Entrenamiento cancelado correctamente.")
        return 0

    except Exception as exc:
        job["status"] = "FAILED"
        job["error"] = str(exc)
        job["completed_at"] = datetime.now(timezone.utc).isoformat()
        _save_job(job_file, job)
        emit("training_failed", error=str(exc))
        log_msg(f"ERROR en entrenamiento: {exc}")
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="RCM SmartCash independent ML training worker")
    parser.add_argument("--job-file", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run_worker(args.job_file))


if __name__ == "__main__":
    main()
