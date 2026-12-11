"""Comprehensive unit and integration tests for RCM SmartCash Phase 6 ML pipeline."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.camera import Camera
from app.cash.models import Acquisition, Annotation, Box, CashObject, Edit
from app.cash.store import DatasetStore
from app.detection import DetectionService
from app.main import create_app
from app.ml.active_learning import ActiveLearningQueue
from app.ml.augmentation import augment_cash_sample
from app.ml.dataset_ops import (
    audit_dataset,
    compute_dhash,
    create_dataset_version,
    export_pilot_dataset_bundle,
    hamming_distance,
    import_pilot_dataset_bundle,
)
from app.ml.hardware import detect_hardware, validate_resource_budget
from app.ml.registry import ModelRegistry, RegistryError
from app.ml.security import SecurityConfig, file_sha256, safe_resolve_under, validate_zip_archive
from app.ml.trainer import TrainingManager, TrainingRequest


def _make_sample_image(seed: int, size: tuple[int, int] = (240, 320)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(55, 195, size=(size[0], size[1], 3), dtype=np.uint8)
    cv2.rectangle(img, (40, 50), (190, 140), (30 + (seed * 17) % 200, 120, 210), -1)
    cv2.putText(img, f"${seed}", (65, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return img


def _populate_approved_dataset(store: DatasetStore) -> None:
    """Create 7 approved samples across train(5)/val(1)/test(1) with distinct sources/sessions."""
    specs = [
        ("train", f"src-tr-{i}", f"sess-tr-{i}", f"spec-tr-{i}", i + 1) for i in range(5)
    ] + [
        ("val", "src-val-1", "sess-val-1", "spec-val-1", 20),
        ("test", "src-test-1", "sess-test-1", "spec-test-1", 30),
    ]
    for split, source, session, specimen, seed in specs:
        img = _make_sample_image(seed)
        acq = Acquisition(authorized=True, source=source, license="Local Test License", split=split, session=session, specimen=specimen)
        ann = Annotation(class_id="banknote_20", box=Box(x1=40, y1=50, x2=190, y2=140), side="front")
        sample = store.add(img, f"img-{seed}.png", acq, [ann])
        store.edit(sample.id, Edit(revision=sample.revision, annotations=[ann], approved=True))


def test_dataset_audit_and_leakage_detection(tmp_path: Path):
    store = DatasetStore(tmp_path / "ds")
    _populate_approved_dataset(store)

    report = audit_dataset(store)
    assert report["total_images"] == 7
    assert report["total_annotated_objects"] == 7
    assert "banknote_20" in report["eligible_classes"]
    assert "banknote_50" in report["unsupported_classes"]
    assert report["ready_for_training"] is True
    assert report["corrupt_images"] == []
    assert report["split_leakage"] == []

    # Perceptual hash similarity check
    img = _make_sample_image(99)
    h1 = compute_dhash(img)
    noisy = np.clip(img.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    h2 = compute_dhash(noisy)
    assert hamming_distance(h1, h2) <= 6


def test_dataset_versioning_and_portable_bundle(tmp_path: Path):
    store = DatasetStore(tmp_path / "ds1")
    _populate_approved_dataset(store)

    version = create_dataset_version(store, train_ratio=0.70, val_ratio=0.20, test_ratio=0.10, respect_existing_splits=True)
    assert version["total_samples"] == 7
    assert version["split_counts"] == {"train": 5, "val": 1, "test": 1}
    assert "banknote_20" in version["eligible_classes"]
    assert Path(version["data_yaml_path"]).is_file()

    # Export from pilot store and import into separate training store
    bundle_zip = tmp_path / "pilot_bundle.zip"
    exp = export_pilot_dataset_bundle(store, bundle_zip)
    assert exp["exported_samples"] == 7

    store2 = DatasetStore(tmp_path / "ds2")
    imp = import_pilot_dataset_bundle(store2, bundle_zip.read_bytes())
    assert imp["added"] == 7
    assert imp["duplicates"] == 0
    assert imp["errors"] == []


def test_augmentation_preserves_valid_boxes():
    img = _make_sample_image(12, size=(300, 400))
    anns = [Annotation(class_id="banknote_50", box=Box(x1=80, y1=70, x2=280, y2=200), side="front")]
    aug_img, aug_anns = augment_cash_sample(img, anns, seed=42)
    assert aug_img.shape == img.shape
    assert len(aug_anns) == 1
    b = aug_anns[0].box
    assert 0 <= b.x1 < b.x2 <= 400
    assert 0 <= b.y1 < b.y2 <= 300


def test_hardware_detection_and_resource_budget(tmp_path: Path):
    hw = detect_hardware(tmp_path)
    assert hw.cpu_cores_logical >= 1
    assert hw.disk_free_gb > 0
    ok_cpu, _, info_cpu = validate_resource_budget(hw, "cpu", 640, 4, "yolo11n.pt")
    assert ok_cpu is True
    assert info_cpu["resolved_device"] == "cpu"

    if not hw.cuda_available:
        ok_cuda, _, info_cuda = validate_resource_budget(hw, "cuda:0", 640, 4, "yolo11n.pt")
        assert ok_cuda is False
        assert any("CUDA" in err for err in info_cuda["errors"])


def test_model_registry_lifecycle_rollback_and_security(tmp_path: Path):
    reg = ModelRegistry(tmp_path / "models_cash")
    w1 = tmp_path / "m1.pt"
    w2 = tmp_path / "m2.pt"
    w1.write_bytes(b"fake-weights-v1")
    w2.write_bytes(b"fake-weights-v2")

    m1 = reg.register_model(
        version="v1.0", base_model="yolo11n.pt", architecture="yolo-unified", dataset_version="ds-1",
        supported_classes=["banknote_20"], training_params={"epochs": 10}, metrics={"map50": 0.61},
        weights_path=w1, license_name="AGPL-3.0", source="local",
    )
    assert m1["status"] == "CANDIDATE"
    assert reg.get_active() is None  # Never auto-activate

    with pytest.raises(RegistryError):
        reg.activate_model(m1["model_id"])  # Cannot activate unapproved CANDIDATE

    reg.approve_model(m1["model_id"])
    reg.activate_model(m1["model_id"])
    assert reg.get_active()["model_id"] == m1["model_id"]

    m2 = reg.register_model(
        version="v2.0", base_model="yolo11n.pt", architecture="yolo-unified", dataset_version="ds-2",
        supported_classes=["banknote_20", "banknote_50"], training_params={"epochs": 20}, metrics={"map50": 0.74},
        weights_path=w2, license_name="AGPL-3.0", source="local",
    )
    reg.approve_model(m2["model_id"])
    reg.activate_model(m2["model_id"])
    assert reg.get_active()["model_id"] == m2["model_id"]
    assert reg.get_model(m1["model_id"])["status"] == "ARCHIVED"

    # Compare models
    cmp = reg.compare_models([m1["model_id"], m2["model_id"]])
    assert len(cmp["compared"]) == 2

    # Rollback to v1.0
    restored = reg.rollback()
    assert restored["model_id"] == m1["model_id"]
    assert reg.get_active()["model_id"] == m1["model_id"]

    # Path traversal & ZIP security checks
    with pytest.raises(ValueError):
        safe_resolve_under(tmp_path, "../../outside.txt")

    bad_zip_buf = BytesIO()
    with ZipFile(bad_zip_buf, "w") as zf:
        zf.writestr("../evil.txt", b"bad")
    bad_zip_buf.seek(0)
    with ZipFile(bad_zip_buf) as zf:
        with pytest.raises(ValueError):
            validate_zip_archive(zf)


def test_external_model_import_verifies_sha256(tmp_path: Path):
    reg = ModelRegistry(tmp_path / "models_cash")
    weights = b"external-onnx-binary-content"
    w_path = tmp_path / "ext.onnx"
    w_path.write_bytes(weights)
    good_sha = file_sha256(w_path)

    buf = BytesIO()
    with ZipFile(buf, "w") as zf:
        zf.writestr("ext.onnx", weights)
        zf.writestr("manifest.json", json.dumps({
            "version": "ext-1.0",
            "license": "Enterprise",
            "source": "Workstation-GPU",
            "sha256": good_sha,
            "supported_classes": ["banknote_100"],
            "weights_filename": "ext.onnx",
        }))
    rec = reg.import_external_model(buf.getvalue())
    assert rec["status"] == "CANDIDATE"
    assert rec["version"] == "ext-1.0"

    # Bad hash must be rejected
    bad_buf = BytesIO()
    with ZipFile(bad_buf, "w") as zf:
        zf.writestr("ext.onnx", weights)
        zf.writestr("manifest.json", json.dumps({
            "version": "ext-bad",
            "license": "Enterprise",
            "source": "Unknown",
            "sha256": "0" * 64,
            "supported_classes": ["banknote_100"],
            "weights_filename": "ext.onnx",
        }))
    with pytest.raises(RegistryError):
        reg.import_external_model(bad_buf.getvalue())


def test_active_learning_diversity_and_human_approval(tmp_path: Path):
    store = DatasetStore(tmp_path / "ds")
    alq = ActiveLearningQueue(store)
    frame = _make_sample_image(55)
    obj = CashObject(
        object_id="obj-1", box=Box(x1=40, y1=50, x2=190, y2=140),
        class_id="banknote_20", kind="banknote", state="LOW_CONFIDENCE",
        methods=["yolo"], score=0.31, score_type="model_uncalibrated",
    )
    reasons = alq.detect_reasons(frame, (obj,))
    assert "low_confidence" in reasons

    item = alq.enqueue_candidate(frame, (obj,), reasons, frame_id=10, model_version="v1", force=True)
    assert item is not None
    # Consecutive identical frame without force should be filtered by cooldown/diversity
    dup = alq.enqueue_candidate(frame, (obj,), reasons, frame_id=11, model_version="v1", force=False)
    assert dup is None

    # Human approves with corrected label
    acq = Acquisition(authorized=True, source="PilotCam", license="Local", split="train", session="s-al")
    anns = [Annotation(class_id="banknote_50", box=Box(x1=40, y1=50, x2=190, y2=140), side="front")]
    approved = alq.approve_item(item["id"], anns, acq, approve_for_training=True)
    assert approved["active_item"]["status"] == "approved"
    assert len(store.all()) == 1
    assert store.all()[0].annotations[0].class_id == "banknote_50"


def test_training_manager_pilot_mode_and_cancel_resume(tmp_path: Path):
    store = DatasetStore(tmp_path / "ds")
    _populate_approved_dataset(store)
    ver = create_dataset_version(store)
    reg = ModelRegistry(tmp_path / "models_cash")
    base_dir = tmp_path / "base_models"
    base_dir.mkdir()
    (base_dir / "yolo11n.pt").write_bytes(b"base-weights")

    mgr = TrainingManager(store, reg, base_models_dir=base_dir)
    req = TrainingRequest(dataset_version=ver["version_id"], base_model="yolo11n.pt", epochs=5, batch_size=2, imgsz=640, device="cpu")

    # PILOT_MODE must block training
    SecurityConfig(reg.root).set_config(operation_mode="PILOT_MODE")
    with pytest.raises(PermissionError):
        mgr.start_training(req, spawn_process=False)

    # TRAINING_MODE allows queueing & cancellation & checkpoint resume
    SecurityConfig(reg.root).set_config(operation_mode="TRAINING_MODE")
    job = mgr.start_training(req, spawn_process=False)
    assert job["status"] == "QUEUED"

    cancelled = mgr.cancel_training(job["job_id"])
    assert cancelled["status"] == "CANCELLED"

    # Simulate saved checkpoint and test resume
    ckpt = tmp_path / "last.pt"
    ckpt.write_bytes(b"ckpt")
    job_file = reg.root / "jobs" / f"{job['job_id']}.json"
    saved = json.loads(job_file.read_text(encoding="utf-8"))
    saved["last_checkpoint"] = str(ckpt)
    job_file.write_text(json.dumps(saved), encoding="utf-8")

    resumed = mgr.resume_training(job["job_id"], spawn_process=False)
    assert resumed["status"] == "QUEUED"
    assert resumed["config"]["resume_checkpoint"] == str(ckpt)


def test_ml_api_and_websocket_integration(tmp_path: Path):
    store = DatasetStore(tmp_path / "ds")
    _populate_approved_dataset(store)
    reg = ModelRegistry(tmp_path / "models_cash")
    cam = Camera()
    det = DetectionService(cam)
    app = create_app(camera=cam, detection=det, cash_store=store, model_registry=reg)

    with TestClient(app) as client:
        assert client.get("/api/ml/hardware").status_code == 200
        assert client.get("/api/ml/mode").json()["operation_mode"] == "TRAINING_MODE"

        val_res = client.post("/api/ml/dataset/validate", json={})
        assert val_res.status_code == 200
        assert val_res.json()["ready_for_training"] is True

        ver_res = client.post("/api/ml/dataset/versions", json={"notes": "test-v1"})
        assert ver_res.status_code == 201

        assert client.get("/api/ml/models").json()["models"] == []

        with client.websocket_connect("/api/ml/ws") as ws:
            msg = ws.receive_json()
            assert msg["mode"] == "TRAINING_MODE"
            event_types = [ev["event_type"] for ev in msg["events"]]
            assert "dataset_validation_started" in event_types
            assert "dataset_validation_completed" in event_types
