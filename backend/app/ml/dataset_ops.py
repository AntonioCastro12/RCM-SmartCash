"""Dataset audit, perceptual deduplication, leak-free splitting, and versioning for RCM SmartCash."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from typing import Any
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from ..cash.models import Acquisition, Annotation, Sample
from ..cash.store import CATALOG, CLASSES, SPLITS, DatasetError, DatasetStore, atomic, decode_image, validate_boxes, yolo_lines
from .security import safe_resolve_under, validate_zip_archive

CATALOG_BY_ID = {entry["id"]: entry for entry in CATALOG}

BLUR_LAPLACIAN_THRESHOLD = 45.0
SMALL_OBJECT_MIN_PX = 24.0
SMALL_OBJECT_MIN_RATIO = 0.002
PERCEPTUAL_HASH_THRESHOLD = 6  # Hamming distance out of 64 bits


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> str:
    """Compute 64-bit difference perceptual hash (dHash) as a 16-char hex string."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return f"{bits:016x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def analyze_image_quality(image: np.ndarray) -> dict[str, Any]:
    """Measure real blur (Laplacian variance) and lighting bucket (HSV V channel)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # Limit resolution for consistent blur measurement
    max_side = max(gray.shape[:2])
    if max_side > 1024:
        scale = 1024.0 / max_side
        gray_eval = cv2.resize(gray, (max(1, int(gray.shape[1] * scale)), max(1, int(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    else:
        gray_eval = gray
    blur_score = float(cv2.Laplacian(gray_eval, cv2.CV_64F).var())
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV) if image.ndim == 3 else None
    mean_v = float(hsv[:, :, 2].mean()) if hsv is not None else float(gray.mean())
    std_v = float(hsv[:, :, 2].std()) if hsv is not None else float(gray.std())
    if mean_v < 70:
        lighting = "dark"
    elif mean_v > 205:
        lighting = "bright"
    else:
        lighting = "normal"
    return {
        "blur_score": round(blur_score, 2),
        "is_blurry": blur_score < BLUR_LAPLACIAN_THRESHOLD,
        "brightness_mean": round(mean_v, 1),
        "brightness_std": round(std_v, 1),
        "lighting": lighting,
        "dhash": compute_dhash(image),
    }


def _group_key(sample: Sample) -> str:
    """Group samples by specimen, session, or source to prevent data leakage across splits."""
    acq = sample.acquisition
    if acq.specimen and acq.specimen.strip():
        return f"specimen:{acq.specimen.strip().casefold()}"
    if acq.session and acq.session.strip():
        return f"session:{acq.session.strip().casefold()}"
    return f"source:{acq.source.strip().casefold()}"


def audit_dataset(
    store: DatasetStore,
    min_train_per_class: int = 5,
    min_val_per_class: int = 1,
    min_test_per_class: int = 1,
) -> dict[str, Any]:
    """Perform a complete, truthful audit of all samples currently in the dataset."""
    store.setup()
    samples = store.all()

    by_status = Counter(s.status for s in samples)
    by_split = Counter(s.acquisition.split for s in samples if s.status != "rejected")
    by_denomination_images = Counter({cid: 0 for cid in CLASSES})
    by_denomination_objects = Counter({cid: 0 for cid in CLASSES})
    approved_by_split_class: dict[str, Counter] = {sp: Counter() for sp in SPLITS}
    by_family = Counter()
    lighting_counts = Counter({"dark": 0, "normal": 0, "bright": 0})
    provenance_map: dict[tuple[str, str], int] = Counter()

    total_objects = 0
    corrupt_images: list[dict[str, str]] = []
    missing_images: list[dict[str, str]] = []
    invalid_annotations: list[dict[str, Any]] = []
    blurry_images: list[dict[str, Any]] = []
    small_objects: list[dict[str, Any]] = []
    exact_duplicates: list[dict[str, Any]] = []
    perceptual_duplicates: list[dict[str, Any]] = []
    split_leakage: list[dict[str, Any]] = []

    occluded_banknotes = 0
    occluded_coins = 0
    folded_banknotes = 0
    stacked_banknotes = 0
    negative_images = 0

    digest_seen: dict[str, str] = {}
    dhash_records: list[tuple[str, str, str]] = []  # (sample_id, dhash, split)
    group_splits: dict[str, set[str]] = defaultdict(set)

    for sample in samples:
        if sample.status == "rejected":
            continue
        sid = str(sample.id)
        provenance_map[(sample.acquisition.source, sample.acquisition.license)] += 1
        group_splits[_group_key(sample)].add(sample.acquisition.split)

        if sample.digest in digest_seen:
            exact_duplicates.append({"sample_id": sid, "duplicate_of": digest_seen[sample.digest], "digest": sample.digest})
        else:
            digest_seen[sample.digest] = sid

        img_path = store.image(sample)
        if not img_path.is_file():
            missing_images.append({"sample_id": sid, "filename": sample.filename, "path": str(img_path)})
            img = None
        else:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                corrupt_images.append({"sample_id": sid, "filename": sample.filename})

        if img is not None:
            quality = analyze_image_quality(img)
            lighting_counts[quality["lighting"]] += 1
            if quality["is_blurry"]:
                blurry_images.append({"sample_id": sid, "filename": sample.filename, "blur_score": quality["blur_score"]})
            dhash = quality["dhash"]
            for prev_id, prev_hash, prev_split in dhash_records:
                dist = hamming_distance(dhash, prev_hash)
                if dist <= PERCEPTUAL_HASH_THRESHOLD:
                    perceptual_duplicates.append({
                        "sample_id": sid,
                        "similar_to": prev_id,
                        "hamming_distance": dist,
                        "cross_split": prev_split != sample.acquisition.split,
                    })
                    if prev_split != sample.acquisition.split:
                        split_leakage.append({
                            "type": "perceptual_duplicate_cross_split",
                            "sample_id": sid,
                            "other_sample_id": prev_id,
                            "splits": sorted({prev_split, sample.acquisition.split}),
                        })
            dhash_records.append((sid, dhash, sample.acquisition.split))

        if not sample.annotations:
            negative_images += 1

        try:
            validate_boxes(sample.annotations, sample.width, sample.height)
        except DatasetError as err:
            invalid_annotations.append({"sample_id": sid, "filename": sample.filename, "reason": str(err)})

        seen_classes_in_sample: set[str] = set()
        img_area = max(1.0, float(sample.width * sample.height))
        for idx, ann in enumerate(sample.annotations):
            total_objects += 1
            if ann.class_id not in CLASSES:
                invalid_annotations.append({
                    "sample_id": sid,
                    "annotation_index": idx,
                    "reason": f"Clase no catalogada o desconocida: {ann.class_id}",
                })
                continue
            by_denomination_objects[ann.class_id] += 1
            seen_classes_in_sample.add(ann.class_id)
            entry = CATALOG_BY_ID[ann.class_id]
            by_family[f"{entry['kind']}_{entry['family']}"] += 1

            bw = ann.box.x2 - ann.box.x1
            bh = ann.box.y2 - ann.box.y1
            if min(bw, bh) < SMALL_OBJECT_MIN_PX or (bw * bh) / img_area < SMALL_OBJECT_MIN_RATIO:
                small_objects.append({
                    "sample_id": sid,
                    "class_id": ann.class_id,
                    "width_px": round(bw, 1),
                    "height_px": round(bh, 1),
                })
            if entry["kind"] == "banknote":
                if ann.occluded:
                    occluded_banknotes += 1
                if ann.folded:
                    folded_banknotes += 1
                if ann.overlapping:
                    stacked_banknotes += 1
            elif entry["kind"] == "coin":
                if ann.occluded:
                    occluded_coins += 1

        for cid in seen_classes_in_sample:
            by_denomination_images[cid] += 1
            if store.exportable(sample):
                approved_by_split_class[sample.acquisition.split][cid] += 1

    for group, splits in group_splits.items():
        if len(splits) > 1:
            split_leakage.append({"type": "group_cross_split", "group": group, "splits": sorted(splits)})

    eligible_classes: list[str] = []
    insufficient_classes: dict[str, dict[str, int]] = {}
    for cid in CLASSES:
        counts = {sp: int(approved_by_split_class[sp][cid]) for sp in SPLITS}
        if (
            counts["train"] >= min_train_per_class
            and counts["val"] >= min_val_per_class
            and counts["test"] >= min_test_per_class
        ):
            eligible_classes.append(cid)
        else:
            insufficient_classes[cid] = counts

    active_total = sum(v for k, v in by_status.items() if k != "rejected")
    blocking_issues: list[str] = []
    if missing_images:
        blocking_issues.append(f"{len(missing_images)} imágenes faltantes en disco.")
    if corrupt_images:
        blocking_issues.append(f"{len(corrupt_images)} imágenes corruptas.")
    if split_leakage:
        blocking_issues.append(f"{len(split_leakage)} posibles fugas de datos entre particiones.")
    if not eligible_classes:
        blocking_issues.append(
            f"Ninguna denominación cumple el mínimo aprobado ({min_train_per_class} train, {min_val_per_class} val, {min_test_per_class} test)."
        )

    provenance = [
        {"source": src, "license": lic, "sample_count": count}
        for (src, lic), count in sorted(provenance_map.items(), key=lambda kv: kv[1], reverse=True)
    ]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_images": active_total,
        "rejected_images": by_status.get("rejected", 0),
        "by_status": dict(by_status),
        "by_split": dict(by_split),
        "total_annotated_objects": total_objects,
        "negative_images": negative_images,
        "distribution_by_denomination_images": dict(by_denomination_images),
        "distribution_by_denomination_objects": dict(by_denomination_objects),
        "approved_by_split_and_class": {sp: dict(approved_by_split_class[sp]) for sp in SPLITS},
        "distribution_by_family": dict(by_family),
        "eligible_classes": eligible_classes,
        "unsupported_classes": [cid for cid in CLASSES if cid not in eligible_classes],
        "insufficient_classes": insufficient_classes,
        "exact_duplicates": exact_duplicates,
        "perceptual_duplicates": perceptual_duplicates,
        "corrupt_images": corrupt_images,
        "missing_images": missing_images,
        "invalid_annotations": invalid_annotations,
        "blurry_images": blurry_images,
        "small_objects": small_objects,
        "occluded_banknotes": occluded_banknotes,
        "occluded_coins": occluded_coins,
        "folded_banknotes": folded_banknotes,
        "stacked_banknotes": stacked_banknotes,
        "lighting_distribution": dict(lighting_counts),
        "split_leakage": split_leakage,
        "provenance": provenance,
        "ready_for_training": len(blocking_issues) == 0,
        "blocking_issues": blocking_issues,
        "thresholds": {
            "min_train_per_class": min_train_per_class,
            "min_val_per_class": min_val_per_class,
            "min_test_per_class": min_test_per_class,
        },
    }


def create_dataset_version(
    store: DatasetStore,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
    respect_existing_splits: bool = True,
    min_train_per_class: int = 5,
    min_val_per_class: int = 1,
    min_test_per_class: int = 1,
    notes: str = "",
) -> dict[str, Any]:
    """Create an immutable, leak-free versioned dataset snapshot under datasets/cash/versions/<version_id>/."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 0.01:
        raise DatasetError("Las proporciones train + val + test deben sumar 1.0.")
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise DatasetError("Todas las proporciones de partición deben ser mayores que cero.")

    store.setup()
    exportable = [s for s in store.all() if store.exportable(s)]
    if not exportable:
        raise DatasetError("No hay muestras aprobadas y válidas para crear una versión del dataset.")

    # Assign splits without group leakage
    assigned: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    if respect_existing_splits:
        group_to_split: dict[str, str] = {}
        for sample in exportable:
            gkey = _group_key(sample)
            sp = sample.acquisition.split
            if gkey in group_to_split and group_to_split[gkey] != sp:
                raise DatasetError(f"Fuga detectada: el grupo '{gkey}' aparece en múltiples particiones.")
            group_to_split[gkey] = sp
            assigned[sp].append(sample)
    else:
        groups: dict[str, list[Sample]] = defaultdict(list)
        for sample in exportable:
            groups[_group_key(sample)].append(sample)
        keys = sorted(groups.keys())
        Random(seed).shuffle(keys)
        total = len(exportable)
        targets = {"train": total * train_ratio, "val": total * val_ratio, "test": total * test_ratio}
        for key in keys:
            grp = groups[key]
            # Assign group to the split furthest below its target ratio
            deficits = {sp: targets[sp] - len(assigned[sp]) for sp in SPLITS}
            chosen = max(SPLITS, key=lambda sp: (deficits[sp], 1 if sp == "train" else 0))
            assigned[chosen].extend(grp)

    # Compute per-split class counts and eligible classes
    split_class_counts: dict[str, Counter] = {sp: Counter() for sp in SPLITS}
    for sp, items in assigned.items():
        for sample in items:
            for cid in {a.class_id for a in sample.annotations if a.class_id in CLASSES}:
                split_class_counts[sp][cid] += 1

    eligible = [
        cid for cid in CLASSES
        if split_class_counts["train"][cid] >= min_train_per_class
        and split_class_counts["val"][cid] >= min_val_per_class
        and split_class_counts["test"][cid] >= min_test_per_class
    ]

    # Compute class balancing weights (inverse frequency normalized) for training split
    train_obj_counts = Counter()
    for sample in assigned["train"]:
        for ann in sample.annotations:
            if ann.class_id in CLASSES:
                train_obj_counts[ann.class_id] += 1
    max_count = max(train_obj_counts.values(), default=1)
    class_weights = {
        cid: round(max_count / train_obj_counts[cid], 3) if train_obj_counts[cid] > 0 else 0.0
        for cid in CLASSES
    }

    version_id = f"ds-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}"
    version_dir = store.root / "versions" / version_id
    for folder in (*(f"images/{sp}" for sp in SPLITS), *(f"labels/{sp}" for sp in SPLITS)):
        (version_dir / folder).mkdir(parents=True, exist_ok=True)

    provenance_records = []
    for sp, items in assigned.items():
        for sample in items:
            src_img = store.image(sample)
            if not src_img.is_file():
                continue
            (version_dir / "images" / sp / f"{sample.id}.png").write_bytes(src_img.read_bytes())
            (version_dir / "labels" / sp / f"{sample.id}.txt").write_text(yolo_lines(sample), encoding="utf-8")
            provenance_records.append({
                "sample_id": str(sample.id),
                "split": sp,
                "source": sample.acquisition.source,
                "license": sample.acquisition.license,
                "session": sample.acquisition.session,
                "specimen": sample.acquisition.specimen,
                "digest": sample.digest,
                "classes": sorted({a.class_id for a in sample.annotations if a.class_id in CLASSES}),
            })

    data_yaml_text = store.data_yaml(version_dir.as_posix())
    atomic(version_dir / "data.yaml", data_yaml_text.encode("utf-8"))

    manifest = {
        "version_id": version_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "seed": seed,
        "respect_existing_splits": respect_existing_splits,
        "split_counts": {sp: len(items) for sp, items in assigned.items()},
        "split_class_counts": {sp: dict(split_class_counts[sp]) for sp in SPLITS},
        "eligible_classes": eligible,
        "unsupported_classes": [cid for cid in CLASSES if cid not in eligible],
        "class_balance_weights": class_weights,
        "data_yaml_path": str(version_dir / "data.yaml"),
        "total_samples": len(provenance_records),
        "samples": provenance_records,
    }
    atomic(version_dir / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"))
    return manifest


def list_dataset_versions(store: DatasetStore) -> list[dict[str, Any]]:
    versions_dir = store.root / "versions"
    if not versions_dir.is_dir():
        return []
    items = []
    for manifest_path in sorted(versions_dir.glob("*/manifest.json"), reverse=True):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            summary = {k: v for k, v in data.items() if k != "samples"}
            items.append(summary)
        except (OSError, ValueError):
            continue
    return items


def export_pilot_dataset_bundle(store: DatasetStore, output_path: Path) -> dict[str, Any]:
    """Export all non-rejected samples (including pending for remote review/training) as a portable ZIP bundle."""
    store.setup()
    samples = [s for s in store.all() if s.status != "rejected"]
    with ZipFile(output_path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("bundle_info.json", json.dumps({
            "format": "rcm-smartcash-pilot-bundle-v1",
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "sample_count": len(samples),
        }, indent=2))
        for sample in samples:
            img_path = store.image(sample)
            if not img_path.is_file():
                continue
            archive.write(img_path, f"raw/{sample.id}.png")
            archive.writestr(f"metadata/{sample.id}.sample.json", sample.model_dump_json(indent=2))
        for cfg in ("catalog.json", "sources.json"):
            cfg_path = store.root / cfg
            if cfg_path.is_file():
                archive.write(cfg_path, cfg)
    return {"exported_samples": len(samples), "bundle_path": str(output_path)}


def import_pilot_dataset_bundle(store: DatasetStore, payload: bytes) -> dict[str, Any]:
    """Import a portable pilot dataset bundle ZIP into the local DatasetStore with strict security checks."""
    store.setup()
    added = 0
    duplicates = 0
    errors: list[str] = []
    try:
        with ZipFile(BytesIO(payload)) as archive:
            validate_zip_archive(archive)
            names = set(archive.namelist())
            meta_files = sorted(n for n in names if n.startswith("metadata/") and n.endswith(".sample.json"))
            if not meta_files:
                raise DatasetError("El paquete ZIP no contiene archivos de metadatos de RCM SmartCash.")
            for meta_name in meta_files:
                try:
                    sample = Sample.model_validate_json(archive.read(meta_name))
                    raw_name = f"raw/{sample.id}.png"
                    if raw_name not in names:
                        errors.append(f"Falta imagen para muestra {sample.id}")
                        continue
                    frame = decode_image(archive.read(raw_name))
                    created = store.add(
                        frame,
                        sample.filename,
                        sample.acquisition,
                        sample.annotations,
                        sample.frame_id,
                        sample.captured_at,
                    )
                    if sample.status == "approved":
                        from ..cash.models import Edit

                        store.edit(created.id, Edit(revision=created.revision, annotations=sample.annotations, approved=True))
                    added += 1
                except Exception as exc:
                    msg = str(exc)
                    if "ya está registrada" in msg:
                        duplicates += 1
                    else:
                        errors.append(f"{meta_name}: {msg}")
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(f"Error al importar el paquete de dataset: {exc}") from exc
    return {"added": added, "duplicates": duplicates, "errors": errors[:25]}
