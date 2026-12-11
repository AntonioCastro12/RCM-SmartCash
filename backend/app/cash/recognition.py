from dataclasses import dataclass
from importlib.util import find_spec
from os import environ
from pathlib import Path
import re
import shutil
from subprocess import PIPE, TimeoutExpired, run
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from .models import Box, CashObject
from .store import CATALOG, CLASSES, MODEL_ROOT, DatasetStore

INFO = {entry["id"]: entry for entry in CATALOG}


@dataclass(frozen=True)
class Proposal:
    box: Box
    kind: str
    class_id: str | None
    score: float | None
    method: str
    partial: bool = False


@dataclass(frozen=True)
class Reference:
    class_id: str
    size: tuple[int, int]
    points: np.ndarray
    features: np.ndarray


def overlap(first: Box, second: Box) -> float:
    width = max(0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0, min(first.y2, second.y2) - max(first.y1, second.y1))
    area = width * height
    return area / (((first.x2-first.x1)*(first.y2-first.y1)) + ((second.x2-second.x1)*(second.y2-second.y1)) - area)


def same_object(first: Proposal, second: Proposal) -> bool:
    if overlap(first.box, second.box) > 0.54:
        return True
    if first.kind != "coin" or second.kind != "coin":
        return False
    a, b = first.box, second.box
    outer = max(a.x2-a.x1, b.x2-b.x1)
    return (abs(a.x1+a.x2-b.x1-b.x2) <= outer*0.18 and abs(a.y1+a.y2-b.y1-b.y2) <= outer*0.18)


def ocr_candidate(tsv: str, kind: str, width: int, height: int) -> str | None:
    allowed = {entry["cents"]: entry["id"] for entry in CATALOG if entry["kind"] == kind}
    rows = {}
    for line in tsv.splitlines():
        columns = line.split("\t")
        if len(columns) != 12 or columns[0] != "5" or not columns[-1].strip():
            continue
        try:
            if float(columns[10]) < 55:
                continue
            x, y, w, h = map(int, columns[6:10])
        except ValueError:
            continue
        rows.setdefault(tuple(columns[1:5]), []).append((x, y, w, h, columns[11].strip().upper()))
    matches = set()
    peso_word = any("PESOS" in word for words in rows.values() for _,_,_,_,word in words)
    for words in rows.values():
        words.sort()
        for left, top, w, h, word in words:
            # Require a prominent token next to the currency context. Full-token matching excludes serials.
            if h < height * 0.09 or left + w / 2 > width * 0.94 or top > height * 0.88:
                continue
            context = word + " " + " ".join(
                text for x, _, _, _, text in words if x != left and abs(x-left) <= width * 0.28
            )
            match = re.fullmatch(r"(\$)?\s*(\d{1,4})(¢|C)?", word)
            if match is None:
                continue
            number = int(match[2])
            cents = "¢" in context or "CENTAVOS" in context or match[3] == "C"
            corner = (left + w/2 < width*0.36 or left + w/2 > width*0.64) and (
                top + h/2 < height*0.38 or top + h/2 > height*0.62
            )
            pesos = "$" in context or "PESOS" in context or (kind == "banknote" and corner and peso_word)
            if cents == pesos:
                continue
            class_id = allowed.get(number if cents else number * 100)
            if class_id:
                matches.add(class_id)
    return next(iter(matches)) if len(matches) == 1 else None


class Tesseract:
    def __init__(self):
        self.executable = environ.get("RCM_TESSERACT") or shutil.which("tesseract")
        default = Path(__file__).resolve().parents[2] / "models" / "tessdata"
        self.tessdata = Path(environ.get("RCM_TESSDATA_DIR", str(default))).resolve()
        self._native = (self.tessdata / "eng.traineddata").is_file() and find_spec("tesserocr") is not None
        self._engine = None

    @property
    def available(self) -> bool:
        return bool(self.executable or self._native)

    def close(self) -> None:
        if self._engine is not None:
            self._engine.End()
            self._engine = None

    def read(self, crop: np.ndarray, kind: str) -> str | None:
        if not self.available or crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        scale = 700 / max(height, width)
        gray = cv2.resize(gray, (max(1, round(width*scale)), max(1, round(height*scale))))
        if self._native:
            try:
                from PIL import Image
                from tesserocr import PSM, PyTessBaseAPI

                if self._engine is None:
                    self._engine = PyTessBaseAPI(path=str(self.tessdata), lang="eng", psm=PSM.SPARSE_TEXT)
                self._engine.SetImage(Image.fromarray(gray))
                return ocr_candidate(self._engine.GetTSVText(0), kind, gray.shape[1], gray.shape[0])
            except (ImportError, RuntimeError, OSError):
                self.close()
                self._native = False
        if not self.executable:
            return None
        _, png = cv2.imencode(".png", gray)
        try:
            result = run(
                [self.executable, "stdin", "stdout", "--psm", "11", "tsv"],
                input=png.tobytes(), stdout=PIPE, stderr=PIPE, timeout=0.85, check=False,
            )
        except (OSError, TimeoutExpired):
            return None
        if result.returncode != 0:
            return None
        return ocr_candidate(result.stdout.decode("utf-8", errors="replace"), kind, gray.shape[1], gray.shape[0])


class CashRecognitionService:
    def __init__(self, store: DatasetStore, model_root: Path = MODEL_ROOT):
        self.store = store
        self.model_root = model_root
        self.ocr = Tesseract()
        self._orb = cv2.ORB_create(nfeatures=850, edgeThreshold=12, fastThreshold=10)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self._references: list[Reference] = []
        self._signature = ()
        self._checked_at = 0.0
        self._model = None
        self._device = "cpu"
        self.model_id: str | None = None
        self.model_version: str | None = None
        self.trained_classes: set[str] = set()
        self.per_class_thresholds: dict[str, float] = {}
        self.model_error: str | None = None
        self._model_stamp: tuple[int, int] | None = None
        self._tracks: list[dict] = []
        self._next_track_id = 1

    def force_reload_model(self) -> None:
        self._checked_at = 0.0
        self._model_stamp = None
        self._refresh()

    def reset_tracks(self) -> None:
        self._tracks.clear()

    @property
    def reference_count(self) -> int:
        return len(self._references)

    def _refresh(self) -> None:
        now = monotonic()
        if now - self._checked_at < 3:
            return
        self._checked_at = now
        available = []
        for path in sorted((self.store.root / "references").glob("*.png"))[:120]:
            try:
                available.append((path, path.stat().st_mtime_ns))
            except FileNotFoundError:
                continue
        signature = tuple((path.name, modified) for path, modified in available)
        if signature != self._signature:
            references = []
            for path, _ in available:
                class_id = path.name.split("--")[0]
                if class_id not in CLASSES:
                    continue
                gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    continue
                gray = limit(gray, 620)
                points, descriptors = self._orb.detectAndCompute(gray, None)
                if descriptors is not None and len(points) >= 14:
                    references.append(Reference(class_id, (gray.shape[1], gray.shape[0]),
                                                np.float32([point.pt for point in points]), descriptors))
            self._references, self._signature = references, signature
        active = self.model_root / "active.json"
        if not active.is_file():
            self._model = self.model_id = self.model_version = self._model_stamp = self.model_error = None
            self.trained_classes = set()
            self.per_class_thresholds = {}
            return
        stat = active.stat()
        stamp = stat.st_mtime_ns, stat.st_size
        if stamp == self._model_stamp:
            return
        self._model_stamp = stamp
        self._model = self.model_id = self.model_version = self.model_error = None
        self.trained_classes = set()
        self.per_class_thresholds = {}
        try:
            import json

            manifest = json.loads(active.read_text(encoding="utf-8"))
            path = (self.model_root / manifest["weights"]).resolve(strict=True)
            if not path.is_relative_to(self.model_root.resolve()) or path.suffix.lower() not in (".pt", ".onnx"):
                raise ValueError("Ruta de pesos inválida")
            if manifest.get("authorized") is not True or not manifest.get("license") or not manifest.get("source"):
                raise ValueError("Falta procedencia, licencia o autorización.")
            from hashlib import file_digest

            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != manifest.get("sha256"):
                    raise ValueError("El hash de los pesos no coincide.")
            import torch
            from ultralytics import YOLO

            self._model = YOLO(str(path), task="detect")
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model_classes = set(self._model.names.values())
            covered = set(manifest["trained_classes"])
            if self._model.task != "detect" or not model_classes <= CLASSES.keys() or not covered or not covered <= model_classes:
                self._model = None
                raise ValueError("El modelo debe detectar clases del catálogo de efectivo.")
            self.model_id = str(manifest.get("model_id") or manifest["version"])
            self.model_version = str(manifest["version"])
            self.trained_classes = covered
            raw_thresh = manifest.get("per_class_thresholds") or {}
            self.per_class_thresholds = {
                str(k): float(v) for k, v in raw_thresh.items() if str(k) in CLASSES
            }
        except (OSError, ValueError, KeyError, ImportError, RuntimeError, TypeError):
            self._model = None
            self.model_error = "No se pudo cargar el modelo de efectivo. Revisa models/cash/active.json."

    def _predict_yolo_region(
        self,
        region_img: np.ndarray,
        offset_x: int,
        offset_y: int,
        full_w: int,
        full_h: int,
        imgsz: int,
        method_tag: str = "yolo",
    ) -> list[Proposal]:
        if self._model is None or min(region_img.shape[:2]) < 16:
            return []
        min_conf = min(self.per_class_thresholds.values(), default=0.25)
        rows = self._model.predict(
            region_img, imgsz=imgsz, conf=max(0.15, min(min_conf, 0.30)), max_det=18, device=self._device, verbose=False
        )[0].boxes
        out: list[Proposal] = []
        if rows is None:
            return out
        for x1, y1, x2, y2, score, label in rows.data.detach().cpu().tolist():
            class_id = self._model.names[int(label)]
            if class_id not in self.trained_classes:
                continue
            threshold = self.per_class_thresholds.get(class_id, 0.30)
            if score < threshold:
                continue
            gx1 = max(0.0, float(offset_x + x1))
            gy1 = max(0.0, float(offset_y + y1))
            gx2 = min(float(full_w), float(offset_x + x2))
            gy2 = min(float(full_h), float(offset_y + y2))
            if gx2 > gx1 and gy2 > gy1:
                out.append(Proposal(Box(x1=gx1, y1=gy1, x2=gx2, y2=gy2), INFO[class_id]["kind"], class_id, float(score), method_tag))
        return out

    def _assign_temporal_track(self, box: Box, class_id: str | None, now: float) -> int:
        # Expire stale tracks older than 2.0 seconds
        self._tracks = [t for t in self._tracks if now - t["seen_at"] <= 2.0]
        best_idx = -1
        best_iou = 0.25
        for idx, tr in enumerate(self._tracks):
            iou = overlap(box, tr["box"])
            if iou > best_iou and (class_id is None or tr["class_id"] is None or tr["class_id"] == class_id):
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            self._tracks[best_idx]["box"] = box
            self._tracks[best_idx]["seen_at"] = now
            if class_id is not None:
                self._tracks[best_idx]["class_id"] = class_id
            return int(self._tracks[best_idx]["track_id"])
        tid = self._next_track_id
        self._next_track_id += 1
        self._tracks.append({"track_id": tid, "box": box, "class_id": class_id, "seen_at": now})
        if len(self._tracks) > 64:
            self._tracks = self._tracks[-64:]
        return tid

    def recognize(
        self,
        image: np.ndarray,
        scopes: list[tuple[int, int, int, int]],
        use_ocr: bool,
        tiled_inference: bool = False,
        inference_imgsz: int = 640,
    ) -> tuple[CashObject, ...]:
        self._refresh()
        height, width = image.shape[:2]
        proposals: list[Proposal] = []
        now = monotonic()

        # Stage 1: Active custom YOLO model (full frame + hand ROIs + optional 2x2 tiled inference for small objects)
        if self._model is not None:
            proposals.extend(self._predict_yolo_region(image, 0, 0, width, height, inference_imgsz, "yolo"))
            # Run targeted ROI inference on hand crops for small coins/banknotes
            for left, top, right, bottom in scopes[:2]:
                if (right - left) < width * 0.85 or (bottom - top) < height * 0.85:
                    roi = image[top:bottom, left:right]
                    proposals.extend(self._predict_yolo_region(roi, left, top, width, height, min(640, inference_imgsz), "yolo_roi"))
            # Optional 2x2 overlapping tiled inference when enabled for distant small objects
            if tiled_inference and max(width, height) >= 640:
                ov_x, ov_y = int(width * 0.12), int(height * 0.12)
                mid_x, mid_y = width // 2, height // 2
                tiles = [
                    (0, 0, min(width, mid_x + ov_x), min(height, mid_y + ov_y)),
                    (max(0, mid_x - ov_x), 0, width, min(height, mid_y + ov_y)),
                    (0, max(0, mid_y - ov_y), min(width, mid_x + ov_x), height),
                    (max(0, mid_x - ov_x), max(0, mid_y - ov_y), width, height),
                ]
                for tx1, ty1, tx2, ty2 in tiles:
                    proposals.extend(
                        self._predict_yolo_region(image[ty1:ty2, tx1:tx2], tx1, ty1, width, height, min(640, inference_imgsz), "yolo_tiled")
                    )

        # Stage 2 (Staged fallback): Run heuristic shape/ORB proposals when no active YOLO model is loaded,
        # or when YOLO produced no confident detections on the frame.
        run_fallback = self._model is None or not any((p.score or 0.0) >= 0.55 for p in proposals)
        if run_fallback:
            for left, top, right, bottom in scopes[:3]:
                small = limit(image[top:bottom, left:right], 760)
                if min(small.shape[:2]) < 32:
                    continue
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                sx, sy = (right - left) / gray.shape[1], (bottom - top) / gray.shape[0]
                for item in (*self._match(gray), *shape_proposals(gray, small)):
                    box = item.box
                    mapped = Box(x1=left + box.x1 * sx, y1=top + box.y1 * sy, x2=left + box.x2 * sx, y2=top + box.y2 * sy)
                    proposals.append(Proposal(mapped, item.kind, item.class_id, item.score, item.method, item.partial))

        proposals.sort(key=lambda item: (item.class_id is not None, item.score or 0), reverse=True)
        groups: list[list[Proposal]] = []
        for item in proposals:
            match = next((group for group in groups if same_object(item, group[0])), None)
            if match is not None:
                match.append(item)
            elif len(groups) < 14:
                groups.append([item])
        output = []
        ocr_calls = 0
        for group in groups:
            item = group[0]
            box = item.box
            cropped = image[int(box.y1):int(box.y2), int(box.x1):int(box.x2)]
            read = None
            if use_ocr and self.ocr.available and ocr_calls < 1 and (item.class_id is not None or min(cropped.shape[:2]) >= 72):
                ocr_calls += 1
                read = self.ocr.read(cropped, item.kind)
            evidence = {proposal.class_id for proposal in group if proposal.class_id}
            if read:
                evidence.add(read)
            partial = item.partial or any(
                item.kind == other[0].kind == "banknote" and 0.16 <= overlap(box, other[0].box) <= 0.54
                for other in groups if other is not group
            )
            state = "UNKNOWN"
            class_id = next(iter(evidence)) if len(evidence) == 1 else None
            methods = sorted({proposal.method for proposal in group} | ({"ocr"} if read else set()))
            if partial:
                state = "OCCLUDED"
            elif len(evidence) > 1:
                state = "REVIEW_REQUIRED"
            elif class_id:
                independent = len({proposal.method.split("_")[0] for proposal in group if proposal.class_id == class_id}) + bool(read)
                state = "RECOGNIZED" if (independent >= 2 and item.score is not None and item.score >= 0.65) else "CANDIDATE"
            elif item.score is not None:
                state = "LOW_CONFIDENCE"
            is_yolo = item.method.startswith("yolo")
            track_id = self._assign_temporal_track(box, class_id, now)
            output.append(CashObject(
                object_id=str(uuid4()), box=box, kind=item.kind, class_id=class_id, state=state,
                methods=methods, score=round(item.score, 3) if item.score is not None else None,
                score_type=("model_uncalibrated" if is_yolo else "heuristic")
                if item.score is not None else None,
                model_id=self.model_id if is_yolo else None,
                cash_track_id=track_id,
            ))
        return tuple(output)

    def _match(self, gray: np.ndarray):
        if not self._references:
            return []
        points, descriptors = self._orb.detectAndCompute(gray, None)
        if descriptors is None or len(points) < 12:
            return []
        height, width = gray.shape
        output = []
        for reference in self._references:
            pairs = self._matcher.knnMatch(reference.features, descriptors, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.74*pair[1].distance]
            if len(good) < 12:
                continue
            src = reference.points[[match.queryIdx for match in good]]
            dst = np.float32([points[match.trainIdx].pt for match in good])
            matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4)
            if matrix is None or mask is None or mask.sum() < 10 or mask.mean() < 0.53:
                continue
            rw, rh = reference.size
            quad = cv2.perspectiveTransform(np.float32([[[0,0],[rw,0],[rw,rh],[0,rh]]]), matrix)[0]
            if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
                continue
            area = cv2.contourArea(quad)
            if area < 600 or area > width*height*1.2:
                continue
            lo, hi = quad.min(axis=0), quad.max(axis=0)
            x1, y1, x2, y2 = max(0.,float(lo[0])), max(0.,float(lo[1])), min(width,float(hi[0])), min(height,float(hi[1]))
            if x2-x1 < 30 or y2-y1 < 24:
                continue
            coverage = cv2.contourArea(cv2.convexHull(src[mask.ravel().astype(bool)])) / (rw*rh)
            if coverage < 0.08:
                continue
            output.append(Proposal(Box(x1=x1,y1=y1,x2=x2,y2=y2), INFO[reference.class_id]["kind"],
                                   reference.class_id, min(0.99, 0.48*mask.mean()+0.3*min(1,mask.sum()/28)+0.22*coverage),
                                   "orb", bool(lo[0]<-5 or lo[1]<-5 or hi[0]>width+5 or hi[1]>height+5)))
        return output


def limit(image: np.ndarray, size: int) -> np.ndarray:
    ratio = size/max(image.shape[:2])
    return image if ratio >= 1 else cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)


def shape_proposals(gray: np.ndarray, color: np.ndarray | None = None) -> list[Proposal]:
    height, width = gray.shape
    filtered = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(filtered, 45, 125)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:28]:
        area = cv2.contourArea(contour)
        length = cv2.arcLength(contour, True)
        if area < 500 or area > width*height*0.82 or length <= 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        ratio = max(w,h)/min(w,h)
        extent = area/(w*h)
        vertices = len(cv2.approxPolyDP(contour, 0.035*length, True))
        circular = 4*np.pi*area/(length*length)
        if ratio <= 1.4 and circular > 0.69 and vertices >= 5:
            kind, quality = "coin", min(0.54, float(circular)*0.58)
            method = "shape"
            if color is not None:
                patch = cv2.cvtColor(color[y:y+h,x:x+w], cv2.COLOR_BGR2LAB)
                yy, xx = np.ogrid[:h, :w]
                radius = ((xx-w/2)/(w/2))**2 + ((yy-h/2)/(h/2))**2
                center = patch[radius < 0.34, 1:].mean(axis=0)
                ring = patch[(radius > 0.64) & (radius < 0.86), 1:].mean(axis=0)
                if np.linalg.norm(center-ring) > 10:
                    method = "shape_bimetal_candidate"
        elif 1.40 <= ratio <= 3.1 and 4 <= vertices <= 6 and extent > 0.55:
            patch = gray[y:y+h,x:x+w]
            if patch.std() < 12:
                continue
            kind, quality = "banknote", min(0.50, extent*0.55)
            method = "shape"
        else:
            continue
        result.append(Proposal(Box(x1=x,y1=y,x2=x+w,y2=y+h), kind, None, quality, method,
                               x <= 1 or y <= 1 or x+w >= width-1 or y+h >= height-1))
    return result
