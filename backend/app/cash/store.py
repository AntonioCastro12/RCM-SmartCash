from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from os import environ
from pathlib import Path
from threading import RLock
from uuid import UUID, uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
from filelock import FileLock, Timeout
import numpy as np

from .events import CashEvents
from .models import Acquisition, Annotation, Edit, Sample

PROJECT = Path(__file__).resolve().parents[3]
ROOT = Path(environ.get("RCM_CASH_DATASET_DIR", str(PROJECT / "datasets" / "cash"))).resolve()
MODEL_ROOT = PROJECT / "models" / "cash"
CONFIG = Path(__file__).resolve().parent
CATALOG = json.loads((CONFIG / "catalog.json").read_text(encoding="utf-8"))
CLASSES = {entry["id"]: index for index, entry in enumerate(CATALOG)}
SPLITS = ("train", "val", "test")
MAX_IMAGE = 16 * 1024 * 1024


class DatasetError(Exception):
    pass


class Conflict(DatasetError):
    pass


def decode_image(data: bytes) -> np.ndarray:
    if len(data) > MAX_IMAGE:
        raise DatasetError("La imagen excede 16 MB.")
    # Pillow checks dimensions before OpenCV allocates the decoded image.
    from PIL import Image

    try:
        with Image.open(BytesIO(data)) as header:
            if header.format not in ("JPEG", "PNG", "WEBP") or header.width * header.height > 16_000_000:
                raise DatasetError("Usa JPG, PNG o WebP de hasta 16 megapíxeles.")
    except (OSError, Image.DecompressionBombError) as error:
        raise DatasetError("Imagen inválida.") from error
    try:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as error:
        raise DatasetError("OpenCV no pudo decodificar la imagen.") from error
    if frame is None:
        raise DatasetError("OpenCV no pudo decodificar la imagen.")
    return frame


def encode(frame: np.ndarray) -> bytes:
    ok, result = cv2.imencode(".png", frame)
    if not ok:
        raise DatasetError("No se pudo guardar el fotograma.")
    return result.tobytes()


def atomic(path: Path, data: bytes) -> None:
    temp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def validate_boxes(annotations: list[Annotation], width: int, height: int) -> None:
    for annotation in annotations:
        if annotation.class_id not in CLASSES and annotation.class_id != "unknown":
            raise DatasetError(f"Clase desconocida: {annotation.class_id}.")
        if annotation.box.x2 > width + 0.0001 or annotation.box.y2 > height + 0.0001:
            raise DatasetError("Un recuadro excede el tamaño de la imagen.")


def yolo_lines(sample: Sample) -> str:
    rows = []
    for annotation in sample.annotations:
        if annotation.class_id not in CLASSES:
            continue
        box = annotation.box
        values = (
            (box.x1 + box.x2) / (2 * sample.width), (box.y1 + box.y2) / (2 * sample.height),
            (box.x2 - box.x1) / sample.width, (box.y2 - box.y1) / sample.height,
        )
        rows.append(f"{CLASSES[annotation.class_id]} " + " ".join(f"{value:.8f}" for value in values))
    return "\n".join(rows) + ("\n" if rows else "")


class DatasetStore:
    def __init__(self, root: Path = ROOT):
        self.root = root
        self.events = CashEvents(root / "metadata" / "training.jsonl")
        self._guard = RLock()
        self._samples: dict[UUID, Sample] = {}
        self._index_mtime = -1
        self._initialized = False

    @contextmanager
    def _writer(self):
        self.setup()
        try:
            with FileLock(str(self.root / ".write.lock"), timeout=8):
                yield
        except Timeout as error:
            raise Conflict("Hay otra escritura de dataset en curso. Reintenta.") from error

    def setup(self) -> None:
        with self._guard:
            if self._initialized:
                return
            self.root.mkdir(parents=True, exist_ok=True)
            for folder in ("references", "raw", "annotated", "crops", "rejected", "metadata",
                           *(f"{kind}/{split}" for kind in ("images", "labels") for split in SPLITS)):
                (self.root / folder).mkdir(parents=True, exist_ok=True)
            for config in ("catalog.json", "sources.json"):
                target = self.root / config
                if not target.exists():
                    atomic(target, (CONFIG / config).read_bytes())
            atomic(self.root / "data.yaml", self.data_yaml(self.root.as_posix()).encode("utf-8"))
            self._initialized = True

    @staticmethod
    def data_yaml(path: str) -> str:
        names = "".join(f"  {index}: {key}\n" for key, index in CLASSES.items())
        return f'path: {json.dumps(path)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}'

    def all(self) -> list[Sample]:
        with self._guard:
            self.setup()
            folder = self.root / "metadata"
            modified = folder.stat().st_mtime_ns
            if modified != self._index_mtime:
                self._samples = {item.id: item for path in folder.glob("*.sample.json")
                                 if (item := Sample.model_validate_json(path.read_bytes()))}
                self._index_mtime = modified
            return sorted(self._samples.values(), key=lambda item: item.created_at, reverse=True)

    def get(self, sample_id: UUID) -> Sample:
        with self._guard:
            self.all()
            if sample_id not in self._samples:
                raise KeyError(sample_id)
            return self._samples[sample_id]

    def image(self, sample: Sample) -> Path:
        directory = "rejected" if sample.status == "rejected" else "raw"
        return self.root / directory / f"{sample.id}.png"

    def add(self, frame: np.ndarray, filename: str, acquisition: Acquisition,
            annotations: list[Annotation] | None = None, frame_id: int | None = None,
            captured_at: datetime | None = None) -> Sample:
        height, width = frame.shape[:2]
        annotation_list = annotations or []
        validate_boxes(annotation_list, width, height)
        digest = sha256(f"{width}x{height}:".encode() + frame.tobytes()).hexdigest()
        encoded = encode(frame)
        with self._guard, self._writer():
            for previous in self.all():
                if previous.digest == digest:
                    raise Conflict("La imagen ya está registrada.")
                same_group = (
                    acquisition.source.casefold() == previous.acquisition.source.casefold()
                    or bool(acquisition.session and acquisition.session == previous.acquisition.session)
                    or bool(acquisition.specimen and acquisition.specimen == previous.acquisition.specimen)
                )
                if same_group and acquisition.split != previous.acquisition.split:
                    raise Conflict("El origen, la sesión o el ejemplar ya pertenece a otra partición.")
            item = Sample(
                id=uuid4(), filename=Path(filename).name, width=width, height=height, digest=digest,
                acquisition=acquisition, annotations=annotation_list, frame_id=frame_id, captured_at=captured_at,
                created_at=datetime.now(timezone.utc),
            )
            path = self.image(item)
            atomic(path, encoded)
            try:
                self._write(item)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            self.events.emit("dataset_sample_added", sample_id=str(item.id), frame_id=frame_id)
            return item

    def edit(self, sample_id: UUID, edit: Edit) -> Sample:
        with self._guard, self._writer():
            item = self.get(sample_id)
            if item.revision != edit.revision or item.status == "rejected":
                raise Conflict("La muestra cambió. Vuelve a cargarla.")
            validate_boxes(edit.annotations, item.width, item.height)
            updated = item.model_copy(update={
                "annotations": edit.annotations, "status": "approved" if edit.approved else "pending",
                "revision": item.revision + 1,
            })
            self._write(updated)
            self._sync_export(updated)
            if updated.annotations != item.annotations or updated.status != "approved":
                self._remove_references(item.id)
            self.events.emit("cash_annotation_corrected", sample_id=str(item.id),
                             annotations=[annotation.model_dump() for annotation in edit.annotations])
            return updated

    def reject(self, sample_id: UUID) -> None:
        with self._guard, self._writer():
            item = self.get(sample_id)
            if item.status == "rejected":
                return
            rejected = item.model_copy(update={"status": "rejected", "revision": item.revision + 1})
            self.image(item).replace(self.image(rejected))
            try:
                self._write(rejected)
            except Exception:
                self.image(rejected).replace(self.image(item))
                raise
            self._sync_export(rejected)
            self._remove_references(item.id)

    def _remove_references(self, sample_id: UUID) -> None:
        for reference in (self.root / "references").glob(f"*--{sample_id}--*.png"):
            reference.unlink(missing_ok=True)

    def _write(self, sample: Sample) -> None:
        atomic(self.root / "metadata" / f"{sample.id}.sample.json", sample.model_dump_json(indent=2).encode("utf-8"))
        self._samples[sample.id] = sample
        self._index_mtime = (self.root / "metadata").stat().st_mtime_ns

    def exportable(self, sample: Sample) -> bool:
        # Unknown objects should not become background examples for a known class.
        return sample.status == "approved" and all(ann.class_id in CLASSES for ann in sample.annotations)

    def _sync_export(self, sample: Sample) -> None:
        split = sample.acquisition.split
        image = self.root / "images" / split / f"{sample.id}.png"
        label = self.root / "labels" / split / f"{sample.id}.txt"
        if self.exportable(sample):
            atomic(image, self.image(sample).read_bytes())
            atomic(label, yolo_lines(sample).encode("utf-8"))
        else:
            image.unlink(missing_ok=True)
            label.unlink(missing_ok=True)

    def reference(self, sample_id: UUID, index: int) -> Path:
        with self._guard, self._writer():
            sample = self.get(sample_id)
            if sample.status != "approved" or not 0 <= index < len(sample.annotations):
                raise DatasetError("Aprueba la muestra y selecciona una anotación.")
            annotation = sample.annotations[index]
            if annotation.class_id not in CLASSES or annotation.side == "unknown" or annotation.occluded or annotation.folded or annotation.overlapping:
                raise DatasetError("La referencia requiere una cara conocida y una pieza visible completa.")
            frame = cv2.imread(str(self.image(sample)))
            box = annotation.box
            crop = frame[int(box.y1):round(box.y2), int(box.x1):round(box.x2)]
            if min(crop.shape[:2]) < 48:
                raise DatasetError("Usa un recorte de al menos 48 píxeles por lado.")
            name = f"{annotation.class_id}--{annotation.side}--{sample.id}--{index}.png"
            file = self.root / "references" / name
            atomic(file, encode(crop))
            return file

    def statistics(self) -> dict:
        samples = self.all()
        included = Counter({key: 0 for key in CLASSES})
        approved = Counter({key: 0 for key in CLASSES})
        for sample in samples:
            if sample.status == "rejected":
                continue
            classes = {a.class_id for a in sample.annotations if a.class_id in CLASSES}
            included.update(classes)
            if self.exportable(sample):
                approved.update(classes)
        return {
            "by_status": dict(Counter(item.status for item in samples)),
            "images_by_class": dict(included), "approved_images_by_class": dict(approved),
            "references": len(list((self.root / "references").glob("*.png"))),
        }

    def export(self, output: Path) -> None:
        with self._guard, self._writer(), ZipFile(output, "w", ZIP_DEFLATED) as archive:
            archive.writestr("data.yaml", self.data_yaml(".").split("\n", 1)[1])
            for split in SPLITS:
                archive.writestr(f"images/{split}/", b"")
                archive.writestr(f"labels/{split}/", b"")
            for sample in self.all():
                if not self.exportable(sample):
                    continue
                split = sample.acquisition.split
                archive.write(self.image(sample), f"images/{split}/{sample.id}.png")
                archive.writestr(f"labels/{split}/{sample.id}.txt", yolo_lines(sample))
                archive.writestr(f"metadata/{sample.id}.json", sample.model_dump_json())
            for config in ("catalog.json", "sources.json"):
                archive.write(self.root / config, config)
