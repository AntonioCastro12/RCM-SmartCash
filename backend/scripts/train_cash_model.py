"""Validate and explicitly train a versioned detector on the approved MXN dataset."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from app.cash.augmentation import augment
from app.cash.events import event
from app.cash.store import CLASSES, MODEL_ROOT, DatasetStore, encode, yolo_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Explicitly start training after validation")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1]/"models/yolo11n.pt")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--permit-transform", action="store_true")
    parser.add_argument("--onnx", action="store_true")
    args = parser.parse_args()
    if args.augment and not args.permit_transform:
        parser.error("Verifica permiso de transformar las reproducciones y usa --permit-transform.")
    store = DatasetStore()
    samples = [item for item in store.all() if store.exportable(item)]
    labels = {split: Counter(class_id for sample in samples if sample.acquisition.split == split
                            for class_id in {item.class_id for item in sample.annotations})
              for split in ("train","val","test")}
    gaps = {key: {split: counts[key] for split,counts in labels.items()} for key in CLASSES
            if labels["train"][key] < 5 or not labels["val"][key] or not labels["test"][key]}
    eligible = [key for key in CLASSES if key not in gaps]
    print(json.dumps({"counts": labels,"insufficient": gaps,"eligible": eligible}, indent=2))
    if not args.train:
        return
    if not eligible:
        parser.error("No hay clases con al menos 5 imágenes de entrenamiento y 1 imagen independiente en val y test.")
    if min(args.epochs,args.batch,args.imgsz,args.patience) < 1 or not args.base.is_file():
        parser.error("Valores de entrenamiento o pesos base locales inválidos.")
    local_base = args.base.resolve()
    version = f"cash-{int(time())}"
    snapshot = MODEL_ROOT / version / "dataset"
    snapshot.mkdir(parents=True,exist_ok=False)
    log = store.root / "metadata" / "training.jsonl"
    def record(kind, **values):
        with log.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(event(kind,version=version,**values))+"\n")
    try:
        import torch
        from ultralytics import YOLO
        for split in labels:
            for folder in ("images","labels"):
                (snapshot/folder/split).mkdir(parents=True,exist_ok=True)
        for sample in samples:
            if any(item.class_id not in eligible for item in sample.annotations):
                continue
            split = sample.acquisition.split
            (snapshot/"images"/split/f"{sample.id}.png").write_bytes(store.image(sample).read_bytes())
            (snapshot/"labels"/split/f"{sample.id}.txt").write_text(yolo_lines(sample),encoding="utf-8")
            if args.augment and split == "train":
                image, annotations = augment(cv2.imread(str(store.image(sample))), sample.annotations, sample.id.int%65535)
                if annotations or not sample.annotations:
                    (snapshot/"images"/split/f"{sample.id}-aug.png").write_bytes(encode(image))
                    (snapshot/"labels"/split/f"{sample.id}-aug.txt").write_text(
                        yolo_lines(sample.model_copy(update={"annotations":annotations})),encoding="utf-8")
        def count_retained(split, key):
            return sum(
                any(line.startswith(str(CLASSES[key]) + " ") for line in file.read_text(encoding="utf-8").splitlines())
                for file in (snapshot / "labels" / split).glob("*.txt") if not file.stem.endswith("-aug")
            )
        if any(count_retained("train", key) < 5 or not count_retained("val", key)
               or not count_retained("test", key) for key in eligible):
            raise ValueError("Las muestras mixtas redujeron la cobertura. Revisa las clases o añade ejemplares.")
        data = snapshot/"data.yaml"
        data.write_text(store.data_yaml(snapshot.as_posix()),encoding="utf-8")
        model = YOLO(str(local_base))
        device = 0 if torch.cuda.is_available() else "cpu"
        record("model_training_started", device=str(device), classes=eligible)
        def progress(trainer):
            metrics = {key: float(value) for key,value in trainer.metrics.items()}
            record("model_training_progress",epoch=trainer.epoch+1,metrics=metrics)
        model.add_callback("on_fit_epoch_end",progress)
        model.train(data=str(data),epochs=args.epochs,batch=args.batch,imgsz=args.imgsz,patience=args.patience,
                    device=device,project=str(MODEL_ROOT/version),name="train",plots=True)
        weights = MODEL_ROOT/version/"train/weights/best.pt"
        trained = YOLO(str(weights))
        metrics = trained.val(data=str(data),split="test",device=device,plots=True,
                              project=str(MODEL_ROOT/version),name="evaluation",imgsz=args.imgsz)
        box = metrics.box
        per_class = {trained.names[int(class_id)]:{
            "precision":float(box.p[index]),"recall":float(box.r[index]), "map50":float(box.ap50[index]),
            "map50_95":float(box.ap[index]),
        } for index,class_id in enumerate(box.ap_class_index)}
        summary = {"metrics":{key:float(value) for key,value in metrics.results_dict.items()}, "per_class":per_class}
        (MODEL_ROOT/version/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        if args.onnx:
            trained.export(format="onnx",imgsz=args.imgsz)
        record("model_training_completed", weights=weights.relative_to(MODEL_ROOT).as_posix(),
               trained_classes=eligible, **summary)
    except Exception as error:
        record("model_training_failed", error=str(error))
        raise

if __name__ == "__main__":
    main()
