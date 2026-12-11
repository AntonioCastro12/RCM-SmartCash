"""Import a local archive or an explicitly authorized entry from the source registry."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.cash.importers import MAX_ARCHIVE, import_zip
from app.cash.models import Acquisition
from app.cash.store import DatasetStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--input", type=Path)
    target.add_argument("--source-id")
    parser.add_argument("--source")
    parser.add_argument("--license")
    parser.add_argument("--permit-confirmed", action="store_true")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--session")
    parser.add_argument("--specimen")
    parser.add_argument("--format", choices=["auto", "yolo", "coco", "voc", "folders"], default="auto")
    parser.add_argument("--mapping", type=Path, help="JSON mapping original class labels to RCM class IDs")
    args = parser.parse_args()
    if not args.permit_confirmed:
        parser.error("Indica --permit-confirmed solo si verificaste los derechos de uso.")
    store = DatasetStore()
    store.setup()
    source, license_text = args.source, args.license
    if args.source_id:
        registry = json.loads((store.root / "sources.json").read_text(encoding="utf-8"))
        entry = next((entry for entry in registry if entry["id"] == args.source_id), None)
        if not entry or entry.get("import") != "authorized_auto" or not entry.get("rights_evidence"):
            parser.error("La fuente no está habilitada para descarga automática.")
        url = entry.get("download_url", "")
        if urlparse(url).scheme != "https":
            parser.error("La URL autorizada debe usar HTTPS.")
        from hashlib import sha256
        with urlopen(url, timeout=15) as response:
            if urlparse(response.url).scheme != "https":
                parser.error("La descarga redirigió fuera de HTTPS.")
            data = response.read(MAX_ARCHIVE + 1)
        if len(data) > MAX_ARCHIVE or sha256(data).hexdigest() != entry.get("sha256"):
            parser.error("El archivo no coincide con el tamaño o SHA-256 autorizado.")
        source, license_text = entry["id"], entry["license"]
    elif args.input.is_dir():
        buffer = BytesIO()
        count = total = 0
        with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
            for path in sorted(args.input.rglob("*")):
                if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(args.input.resolve()):
                    continue
                count += 1
                total += path.stat().st_size
                if count > 1800 or total > 3*MAX_ARCHIVE:
                    parser.error("La carpeta excede los límites de una importación.")
                archive.write(path, path.relative_to(args.input).as_posix())
        data = buffer.getvalue()
    else:
        with args.input.open("rb") as stream:
            data = stream.read(MAX_ARCHIVE + 1)
    if not source or not license_text:
        parser.error("Indica --source y --license para archivos locales.")
    acquisition = Acquisition(authorized=True, source=source, license=license_text, split=args.split,
                              session=args.session, specimen=args.specimen)
    mapping = json.loads(args.mapping.read_text(encoding="utf-8")) if args.mapping else {}
    report = import_zip(store, data, acquisition, args.format, mapping)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
