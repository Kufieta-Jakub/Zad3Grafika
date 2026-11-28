"""Przygotowuje zbiór danych do treningu w folderze dataset/.

1) Paczka z Roboflow (format YOLO):   python prepare_data.py paczka.zip
2) Własne zdjęcia z etykietami:       python prepare_data.py moje_dane
   gdzie moje_dane/ zawiera:  images/  labels/  classes.txt
"""
import argparse
import random
import shutil
import zipfile
from pathlib import Path

import yaml

from detector import polish

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def write_yaml(names, splits):
    # Pliki z etykietami używają numerów klas, więc nazwy można bezpiecznie przetłumaczyć.
    names = [polish(str(name)) for name in names]
    config = {"path": DATASET.as_posix(), **splits, "names": dict(enumerate(names))}
    target = DATASET / "data.yaml"
    target.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                      encoding="utf-8")
    print(f"Zapisano {target}  (liczba klas: {len(names)})")
    print("Klasy:", ", ".join(names))
    print("Nazwy po angielsku dopisz w POLISH_NAMES w detector.py.")


def polygons_to_boxes():
    """Roboflow potrafi mieszać ramki i wielokąty - zamieniamy wszystko na ramki."""
    changed = 0
    for label in DATASET.glob("*/labels/*.txt"):
        lines, modified = [], False
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) > 5:  # klasa x1 y1 x2 y2 x3 y3 ...
                xs = [float(v) for v in parts[1::2]]
                ys = [float(v) for v in parts[2::2]]
                line = (f"{parts[0]} {(min(xs) + max(xs)) / 2:.6f} "
                        f"{(min(ys) + max(ys)) / 2:.6f} "
                        f"{max(xs) - min(xs):.6f} {max(ys) - min(ys):.6f}")
                modified = True
            lines.append(line)
        if modified:
            label.write_text("\n".join(lines) + "\n", encoding="utf-8")
            changed += 1
    if changed:
        print(f"Zamieniono wielokąty na ramki w {changed} plikach.")


def fix_roboflow():
    """Poprawia ścieżki w data.yaml pobranym z Roboflow."""
    config = yaml.safe_load((DATASET / "data.yaml").read_text(encoding="utf-8"))
    names = config["names"]
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names)]

    splits = {}
    for key, folders in {"train": ["train"], "val": ["valid", "val"], "test": ["test"]}.items():
        for folder in folders:
            if (DATASET / folder / "images").is_dir():
                splits[key] = f"{folder}/images"
                break
    if "train" not in splits or "val" not in splits:
        raise SystemExit("W paczce brakuje folderów train/images oraz valid/images.")
    polygons_to_boxes()
    write_yaml(names, splits)


def check_label(path: Path, class_count: int):
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            class_id = int(parts[0])
            values = [float(v) for v in parts[1:]]
        except ValueError:
            raise SystemExit(f"{path}, linia {number}: to nie są liczby.")
        if len(values) != 4 or not 0 <= class_id < class_count \
                or not all(0 <= v <= 1 for v in values):
            raise SystemExit(f"{path}, linia {number}: oczekiwano 'klasa x y szer wys' "
                             "(klasa od 0, reszta w zakresie 0-1).")


def split_own(source: Path, val_part: float):
    classes_file = source / "classes.txt"
    if not classes_file.is_file() or not (source / "images").is_dir():
        raise SystemExit(f"W {source} potrzebne są: images/, labels/ i classes.txt")
    names = [line.strip() for line in
             classes_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    pairs, skipped = [], 0
    for image in sorted((source / "images").iterdir()):
        if image.suffix.lower() not in EXTENSIONS:
            continue
        label = source / "labels" / f"{image.stem}.txt"
        if label.is_file():
            check_label(label, len(names))
            pairs.append((image, label))
        else:
            skipped += 1
    if len(pairs) < 2:
        raise SystemExit("Potrzeba co najmniej 2 opisanych zdjęć (w praktyce setek).")

    random.Random(42).shuffle(pairs)
    val_count = max(1, round(len(pairs) * val_part))
    for split, items in (("valid", pairs[:val_count]), ("train", pairs[val_count:])):
        for kind in ("images", "labels"):
            (DATASET / split / kind).mkdir(parents=True, exist_ok=True)
        for image, label in items:
            shutil.copy2(image, DATASET / split / "images" / image.name)
            shutil.copy2(label, DATASET / split / "labels" / label.name)
        print(f"{split}: {len(items)} zdjęć")
    if skipped:
        print(f"Pominięto {skipped} zdjęć bez pliku z etykietami.")
    write_yaml(names, {"train": "train/images", "val": "valid/images"})


def main():
    parser = argparse.ArgumentParser(description="Przygotowanie danych do treningu YOLO")
    parser.add_argument("source", type=Path, help="plik .zip z Roboflow albo folder z danymi")
    parser.add_argument("--val", type=float, default=0.2, help="część na walidację (0.2 = 20%%)")
    args = parser.parse_args()

    if not args.source.exists():
        raise SystemExit(f"Nie ma takiego pliku/folderu: {args.source}")
    if DATASET.exists() and any(DATASET.iterdir()):
        raise SystemExit(f"Folder {DATASET} nie jest pusty - usuń go lub zmień nazwę.")

    if args.source.suffix.lower() == ".zip":
        DATASET.mkdir(exist_ok=True)
        with zipfile.ZipFile(args.source) as archive:
            archive.extractall(DATASET)
        if not (DATASET / "data.yaml").is_file():
            raise SystemExit("W paczce nie ma data.yaml - pobierz dane w formacie YOLO.")
        fix_roboflow()
    else:
        split_own(args.source, args.val)


if __name__ == "__main__":
    main()
