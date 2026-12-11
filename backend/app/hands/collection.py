import json
from os import environ
from pathlib import Path
from uuid import uuid4

import cv2
from numpy import ndarray

from .models import HandStatus

DEFAULT_DATASET = Path(__file__).resolve().parents[3] / "datasets" / "hands"
DATASET = Path(environ.get("RCM_HANDS_DATASET_DIR", str(DEFAULT_DATASET))).resolve()


def collect(image: ndarray, status: HandStatus, camera_kind: str | None, directory: Path = DATASET) -> str:
    sample = str(uuid4())
    raw = directory / "raw" / f"{sample}.png"
    metadata = directory / "metadata" / f"{sample}.json"
    temporary = metadata.with_suffix(".tmp")
    height, width = image.shape[:2]
    written: list[Path] = []
    for name in ("raw", "crops", "metadata"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    try:
        written.append(raw)
        if not cv2.imwrite(str(raw), image):
            raise OSError("No se pudo escribir el fotograma.")
        hands = []
        for hand in status.hands:
            if hand.tracking_status != "active":
                continue
            box = hand.bounding_box
            x1, y1, x2, y2 = max(0, box.x1), max(0, box.y1), min(width, box.x2 + 1), min(height, box.y2 + 1)
            crop_path = directory / "crops" / f"{sample}-{hand.hand_track_id}.png"
            crop = image[y1:y2, x1:x2]
            if crop.size:
                written.append(crop_path)
                if not cv2.imwrite(str(crop_path), crop):
                    raise OSError("No se pudo escribir el recorte.")
            hands.append({
                **hand.model_dump(mode="json", exclude={"trajectory"}),
                "crop": crop_path.relative_to(directory).as_posix() if crop.size else None,
                "crop_origin": {"x": x1, "y": y1},
            })
        written.append(temporary)
        payload = {
            "sample_id": sample, "camera_id": status.camera_id, "camera_kind": camera_kind,
            "timestamp": status.timestamp.isoformat() if status.timestamp else None,
            "frame_id": status.frame_id, "tracking_session_id": status.tracking_session_id,
            "resolution": {"width": width, "height": height}, "raw": raw.relative_to(directory).as_posix(),
            "orientation": {"rotation": status.settings.rotation, "mirrored": status.settings.mirrored},
            "hands": hands,
        }
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(metadata)
        return sample
    except Exception:
        for file in written:
            file.unlink(missing_ok=True)
        raise
