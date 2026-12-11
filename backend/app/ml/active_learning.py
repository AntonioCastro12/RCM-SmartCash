"""Active Learning review queue with perceptual diversity filtering and human approval."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import RLock
from time import monotonic
from typing import Any, Literal
from uuid import uuid4

import cv2
import numpy as np

from ..cash.models import Acquisition, Annotation, Box, CashObject, Edit
from ..cash.store import CLASSES, DatasetError, DatasetStore, atomic, encode
from .dataset_ops import analyze_image_quality, compute_dhash, hamming_distance

ActiveReason = Literal[
    "low_confidence",
    "ambiguous_denomination",
    "ocr_model_discrepancy",
    "unknown_cash",
    "user_correction",
    "underrepresented_condition",
]

DIVERSITY_HAMMING_THRESHOLD = 10
MIN_COOLDOWN_SECONDS = 4.0
MAX_QUEUE_ITEMS = 250


class ActiveLearningQueue:
    """Stores diverse candidate frames for human review before entering the training dataset.
    Never auto-approves predictions as ground truth and never triggers automatic retraining.
    """

    def __init__(self, store: DatasetStore):
        self.store = store
        self.root = store.root / "active_learning"
        self._lock = RLock()
        self._last_saved_at = 0.0
        self._recent_hashes: list[str] = []

    def setup(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        (self.root / "items").mkdir(parents=True, exist_ok=True)

    def detect_reasons(self, frame: np.ndarray, objects: tuple[CashObject, ...]) -> list[ActiveReason]:
        """Identify whether a live frame qualifies as an active learning candidate."""
        if not objects:
            return []
        reasons: list[ActiveReason] = []
        for obj in objects:
            if obj.state == "LOW_CONFIDENCE" or (obj.score is not None and 0.15 <= obj.score < 0.55):
                if "low_confidence" not in reasons:
                    reasons.append("low_confidence")
            if obj.state == "REVIEW_REQUIRED":
                if "ocr_model_discrepancy" not in reasons and "ocr" in obj.methods and "yolo" in obj.methods:
                    reasons.append("ocr_model_discrepancy")
                elif "ambiguous_denomination" not in reasons:
                    reasons.append("ambiguous_denomination")
            if obj.state == "UNKNOWN":
                if "unknown_cash" not in reasons:
                    reasons.append("unknown_cash")
        quality = analyze_image_quality(frame)
        if quality["lighting"] in ("dark", "bright") or quality["is_blurry"]:
            if "underrepresented_condition" not in reasons:
                reasons.append("underrepresented_condition")
        return reasons

    def enqueue_candidate(
        self,
        frame: np.ndarray,
        objects: tuple[CashObject, ...],
        reasons: list[ActiveReason],
        frame_id: int | None = None,
        model_version: str | None = None,
        force: bool = False,
    ) -> dict[str, Any] | None:
        """Save a diverse candidate sample if it passes cooldown and perceptual deduplication."""
        if not reasons:
            return None
        with self._lock:
            now = monotonic()
            if not force and (now - self._last_saved_at) < MIN_COOLDOWN_SECONDS:
                return None
            self.setup()
            dhash = compute_dhash(frame)
            if not force:
                for prev in self._recent_hashes[-40:]:
                    if hamming_distance(dhash, prev) <= DIVERSITY_HAMMING_THRESHOLD:
                        return None
            existing = list((self.root / "items").glob("*.json"))
            if len(existing) >= MAX_QUEUE_ITEMS:
                return None

            item_id = str(uuid4())
            quality = analyze_image_quality(frame)
            proposed_annotations = [
                {
                    "class_id": obj.class_id or "unknown",
                    "box": obj.box.model_dump(),
                    "side": "unknown",
                    "folded": False,
                    "occluded": obj.state == "OCCLUDED",
                    "overlapping": False,
                    "predicted_score": obj.score,
                    "predicted_methods": obj.methods,
                }
                for obj in objects
            ]
            record = {
                "id": item_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "status": "pending_review",
                "reasons": list(reasons),
                "frame_id": frame_id,
                "model_version": model_version,
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "dhash": dhash,
                "quality": quality,
                "proposed_annotations": proposed_annotations,
            }
            atomic(self.root / "images" / f"{item_id}.png", encode(frame))
            atomic(self.root / "items" / f"{item_id}.json", json.dumps(record, indent=2, ensure_ascii=False).encode("utf-8"))
            self._last_saved_at = now
            self._recent_hashes.append(dhash)
            if len(self._recent_hashes) > 60:
                self._recent_hashes = self._recent_hashes[-60:]
            return record

    def list_items(self, status: str = "pending_review") -> list[dict[str, Any]]:
        with self._lock:
            self.setup()
            items = []
            for path in sorted((self.root / "items").glob("*.json"), reverse=True):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if status == "all" or data.get("status") == status:
                        items.append(data)
                except (OSError, ValueError):
                    continue
            items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            return items

    def get_item(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            self.setup()
            path = self.root / "items" / f"{item_id}.json"
            if not path.is_file():
                raise KeyError(item_id)
            return json.loads(path.read_text(encoding="utf-8"))

    def image_path(self, item_id: str) -> Path:
        path = self.root / "images" / f"{item_id}.png"
        if not path.is_file():
            raise KeyError(item_id)
        return path

    def approve_item(
        self,
        item_id: str,
        annotations: list[Annotation],
        acquisition: Acquisition,
        approve_for_training: bool = True,
    ) -> dict[str, Any]:
        """Human-verified approval: moves candidate into DatasetStore with human-corrected labels."""
        with self._lock:
            item = self.get_item(item_id)
            if item.get("status") != "pending_review":
                raise DatasetError("Esta muestra ya fue revisada.")
            img_file = self.image_path(item_id)
            frame = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
            if frame is None:
                raise DatasetError("No se pudo leer la imagen de la cola de revisión.")
            sample = self.store.add(
                frame,
                f"active-{item_id[:8]}.png",
                acquisition,
                annotations,
                item.get("frame_id"),
            )
            if approve_for_training and all(a.class_id in CLASSES for a in annotations):
                sample = self.store.edit(
                    sample.id,
                    Edit(revision=sample.revision, annotations=annotations, approved=True),
                )
            item["status"] = "approved"
            item["dataset_sample_id"] = str(sample.id)
            item["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            atomic(self.root / "items" / f"{item_id}.json", json.dumps(item, indent=2, ensure_ascii=False).encode("utf-8"))
            return {"active_item": item, "dataset_sample": sample.model_dump(mode="json")}

    def reject_item(self, item_id: str, reason: str = "") -> dict[str, Any]:
        with self._lock:
            item = self.get_item(item_id)
            item["status"] = "rejected"
            item["rejection_reason"] = reason
            item["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            atomic(self.root / "items" / f"{item_id}.json", json.dumps(item, indent=2, ensure_ascii=False).encode("utf-8"))
            img_file = self.root / "images" / f"{item_id}.png"
            img_file.unlink(missing_ok=True)
            return item
