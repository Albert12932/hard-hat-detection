import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from PIL import Image

from .config import CLASSES, DATASET, SEED


def prepare(archive, limit):
    dataset = DATASET.parent # TODO
    if dataset.exists():
        raise SystemExit(f"Уже существует {dataset}. Для нового разбиения укажи другой PROJECT_DATA.")
    rows = []
    seen = set()
    with ZipFile(archive) as source:
        images = {
            Path(name).stem: name
            for name in source.namelist()
            if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}
        }
        for name in sorted(source.namelist()):
            if not name.endswith(".xml") or Path(name).stem not in images:
                continue
            image = images[Path(name).stem]
            with Image.open(BytesIO(source.read(image))) as pixels:
                fingerprint = hashlib.sha256(str(pixels.size).encode() + pixels.convert("RGB").tobytes()).hexdigest()
                width, height = pixels.size
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            labels = []
            for obj in ET.fromstring(source.read(name)).findall("object"):
                cls = obj.findtext("name")
                if cls not in CLASSES:
                    continue
                box = obj.find("bndbox")
                x1, y1, x2, y2 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                if x2 > x1 and y2 > y1:
                    coords = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                              (x2 - x1) / width, (y2 - y1) / height)
                    labels.append(f"{CLASSES[cls]} " + " ".join(f"{value:.8f}" for value in coords))
            rows.append((image, labels))

        random.Random(SEED).shuffle(rows)
        rows = rows[:limit]
        if len(rows) < 10:
            raise SystemExit("Для разбиения нужно минимум 10 изображений.")
        n_train, n_val = len(rows) * 8 // 10, len(rows) // 10
        splits = {
            "train": rows[:n_train],
            "val": rows[n_train:n_train + n_val],
            "test": rows[n_train + n_val:],
        }
        manifest = {}
        for split, items in splits.items():
            image_dir, label_dir = dataset / "images" / split, dataset / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            counts = dict.fromkeys(CLASSES, 0)
            for image, labels in items:
                path = Path(image)
                (image_dir / path.name).write_bytes(source.read(image))
                (label_dir / path.with_suffix(".txt").name).write_text("\n".join(labels))
                for cls, index in CLASSES.items():
                    counts[cls] += sum(line.startswith(f"{index} ") for line in labels)
            manifest[split] = {
                "images": [Path(image).name for image, _ in items],
                "boxes": counts,
            }
            print(split, len(items), counts)
    (dataset / "split.json").write_text(json.dumps(manifest, indent=2))
    # Ultralytics accepts JSON syntax in YAML. An absolute path also works in Docker.
    DATASET.write_text(json.dumps({
        "path": str(dataset), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": list(CLASSES),
    }, indent=2))
