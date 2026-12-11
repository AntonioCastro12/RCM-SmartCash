from collections import defaultdict
from io import BytesIO
import json
from pathlib import PurePosixPath
import re
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import yaml

from .models import Acquisition, Annotation, Box
from .store import CLASSES, MAX_IMAGE, Conflict, DatasetError, DatasetStore, decode_image

MAX_ARCHIVE = 96 * 1024 * 1024
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def canonical(name: str, mapping: dict[str, str]) -> str:
    key = mapping.get(name, name).strip().lower()
    if key in CLASSES or key == "unknown":
        return key
    note = re.fullmatch(r"(?:billete|banknote)[ _-]*(20|50|100|200|500|1000)(?:[ _-]*pesos?)?", key)
    if note:
        return f"banknote_{note[1]}"
    raise DatasetError(f"Mapea explícitamente la clase «{name}» al catálogo.")


def detect_format(names: set[str]) -> str:
    if any(name.endswith(".yaml") or name.endswith("/classes.txt") or name == "classes.txt" for name in names):
        return "yolo"
    if any(name.lower().endswith(".xml") for name in names):
        return "voc"
    if any(name.lower().endswith(".json") for name in names):
        return "coco"
    return "folders"


def import_zip(store: DatasetStore, payload: bytes, acquisition: Acquisition,
               format_name: str = "auto", mapping: dict[str, str] | None = None) -> dict:
    if len(payload) > MAX_ARCHIVE:
        raise DatasetError("El ZIP excede 96 MB.")
    try:
        with ZipFile(BytesIO(payload)) as archive:
            content = {}
            total = 0
            for member in archive.infolist():
                path = PurePosixPath(member.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in member.filename or ":" in member.filename:
                    raise DatasetError("Ruta ZIP inválida.")
                if member.is_dir():
                    continue
                name = path.as_posix()
                if name in content or member.file_size > MAX_IMAGE or len(content) >= 1800:
                    raise DatasetError("Entradas duplicadas o límites del ZIP excedidos.")
                total += member.file_size
                if total > 3 * MAX_ARCHIVE:
                    raise DatasetError("El contenido descomprimido excede el límite.")
                content[name] = archive.read(member)
    except (BadZipFile, OSError, RuntimeError, NotImplementedError) as error:
        raise DatasetError("ZIP inválido o formato de compresión no admitido.") from error
    selected = detect_format(set(content)) if format_name == "auto" else format_name
    images = sorted(name for name in content if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES
                    and "__MACOSX" not in PurePosixPath(name).parts)
    if not images:
        raise DatasetError("El ZIP no contiene imágenes compatibles.")
    m = mapping or {}
    try:
        reader = build_reader(selected, content, m)
    except (ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError, ElementTree.ParseError) as error:
        raise DatasetError("No se pudo leer el esquema de anotaciones.") from error
    counts, errors = defaultdict(int), []
    added = duplicates = rejected = 0
    for name in images:
        try:
            image = decode_image(content[name])
            height, width = image.shape[:2]
            annotations = reader(name, width, height)
            store.add(image, name, acquisition, annotations=annotations)
            added += 1
            for class_id in {annotation.class_id for annotation in annotations}:
                counts[class_id] += 1
        except (DatasetError, ValueError, TypeError, KeyError, AttributeError, IndexError, ElementTree.ParseError) as error:
            if isinstance(error, Conflict) and str(error) == "La imagen ya está registrada.":
                duplicates += 1
            else:
                rejected += 1
                if len(errors) < 30:
                    errors.append(f"{name}: {error}")
    return {"format": selected, "added": added, "duplicates": duplicates, "rejected": rejected,
            "classes": dict(counts), "errors": errors}


def build_reader(format_name: str, files: dict[str, bytes], mapping: dict[str, str]):
    if format_name == "folders":
        def folder(name, width, height):
            class_id = PurePosixPath(name).parent.name
            # A classification label carries no localization; leave a whole-image suggestion for review.
            return [Annotation(class_id=canonical(class_id, mapping), box=Box(x1=0, y1=0, x2=width, y2=height))]
        return folder

    if format_name == "coco":
        by_file = {}
        for name, data in files.items():
            if not name.lower().endswith(".json"):
                continue
            doc = json.loads(data)
            if not isinstance(doc, dict) or not {"images", "categories", "annotations"} <= doc.keys():
                continue
            classes = {category["id"]: category["name"] for category in doc["categories"]}
            boxes = defaultdict(list)
            for item in doc["annotations"]:
                boxes[item["image_id"]].append(item)
            for image in doc["images"]:
                path = image["file_name"].replace("\\", "/")
                split = PurePosixPath(name).parent
                options = (str(split / path), path)
                matched = next((option for option in options if option in files), None)
                if matched is None:
                    matches = [entry for entry in files if PurePosixPath(entry).name == PurePosixPath(path).name]
                    matched = matches[0] if len(matches) == 1 else None
                if matched is not None:
                    by_file[matched] = (classes, boxes[image["id"]])

        def coco(name, width, height):
            if name not in by_file:
                raise DatasetError("La imagen no figura en el manifiesto COCO.")
            classes, boxes = by_file[name]
            output = []
            for item in boxes:
                x, y, w, h = item["bbox"]
                output.append(Annotation(class_id=canonical(classes[item["category_id"]], mapping),
                                         box=Box(x1=x, y1=y, x2=x+w, y2=y+h), occluded=bool(item.get("iscrowd"))))
            return output
        return coco

    if format_name == "voc":
        def voc(name, width, height):
            path = PurePosixPath(name)
            raw = files.get(str(path.with_suffix(".xml"))) or unique(files, path.stem + ".xml")
            if raw is None:
                raise DatasetError("Falta el XML VOC.")
            if b"<!DOCTYPE" in raw.upper():
                raise DatasetError("El XML no admite DTD.")
            output = []
            for item in ElementTree.fromstring(raw).findall("object"):
                box = item.find("bndbox")
                if box is None:
                    raise DatasetError("Objeto VOC sin recuadro.")
                x1, y1, x2, y2 = (float(box.findtext(key, "nan"))
                                  for key in ("xmin", "ymin", "xmax", "ymax"))
                output.append(Annotation(class_id=canonical(item.findtext("name", ""), mapping),
                                         box=Box(x1=x1-1, y1=y1-1, x2=x2, y2=y2),
                                         occluded=item.findtext("truncated") == "1"))
            return output
        return voc

    if format_name != "yolo":
        raise DatasetError("Formato de dataset no admitido.")
    names = None
    yaml_file = next((raw for name, raw in files.items() if PurePosixPath(name).suffix == ".yaml"), None)
    if yaml_file is not None:
        names = yaml.safe_load(yaml_file).get("names")
    if names is None:
        raw = unique(files, "classes.txt")
        names = raw.decode("utf-8-sig").splitlines() if raw else None
    if names is None:
        raise DatasetError("El ZIP YOLO requiere names en data.yaml o classes.txt.")

    def yolo(name, width, height):
        path = PurePosixPath(name)
        pieces = list(path.parts)
        if "images" in pieces:
            pieces[pieces.index("images")] = "labels"
        label = str(PurePosixPath(*pieces).with_suffix(".txt"))
        raw = files.get(label, unique(files, path.stem + ".txt"))
        if raw is None:
            raise DatasetError("Falta la etiqueta YOLO. Usa un archivo vacío para un negativo.")
        output = []
        for line in raw.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            cls, x, y, w, h = line.split()
            index = int(cls)
            if index < 0:
                raise DatasetError("Índice YOLO negativo.")
            class_name = names.get(index, names.get(str(index))) if isinstance(names, dict) else names[index]
            x, y, w, h = map(float, (x, y, w, h))
            left, top, right, bottom = (x-w/2, y-h/2, x+w/2, y+h/2)
            if not (-1e-6 <= left < right <= 1.000001 and -1e-6 <= top < bottom <= 1.000001):
                raise DatasetError("Coordenadas YOLO fuera de imagen.")
            output.append(Annotation(class_id=canonical(class_name, mapping),
                                     box=Box(x1=max(0, left)*width, y1=max(0, top)*height,
                                             x2=min(1, right)*width, y2=min(1, bottom)*height)))
        return output
    return yolo


def unique(files: dict[str, bytes], basename: str) -> bytes | None:
    matches = [raw for name, raw in files.items() if PurePosixPath(name).name == basename]
    return matches[0] if len(matches) == 1 else None
