"""Trening YOLO na własnych danych.

python train.py                       (domyślnie 100 epok)
python train.py --epochs 30 --batch 4
"""
import argparse
import random
import shutil
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

from detector import PRETRAINED_MODEL, ROOT, TRAINED_MODEL


def sample_data(data: Path, fraction: float) -> Path:
    """Tworzy data_part.yaml z LOSOWĄ częścią opisanych zdjęć treningowych.

    Opcja fraction w Ultralytics bierze pierwsze pliki po nazwie, a w części
    zbiorów są to głównie zdjęcia bez żadnych ramek.
    """
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    images = (data.parent / config.get("path", "") / config["train"]).resolve()
    labels = images.parent / "labels"
    labelled = []
    for image in sorted(images.iterdir()):
        label = labels / f"{image.stem}.txt"
        if label.is_file() and label.stat().st_size > 0:
            labelled.append(image)
    if not labelled:
        raise SystemExit(f"Brak opisanych zdjęć w {images}")

    count = max(1, round(len(labelled) * fraction))
    chosen = random.Random(42).sample(labelled, count)
    list_file = data.parent.resolve() / "train_part.txt"
    list_file.write_text("\n".join(str(p) for p in chosen), encoding="utf-8")

    config["train"] = str(list_file)
    part = data.parent / "data_part.yaml"
    part.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")
    print(f"Losowo wybrano {count} z {len(labelled)} opisanych zdjęć treningowych.")
    return part


def main():
    parser = argparse.ArgumentParser(description="Trening modelu do rozpoznawania produktów")
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "data.yaml")
    parser.add_argument("--model", default=str(PRETRAINED_MODEL),
                        help="model startowy (transfer learning)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="część zdjęć treningowych, np. 0.05 na próbę")
    args = parser.parse_args()

    if not args.data.is_file():
        raise SystemExit(f"Brak {args.data} - najpierw uruchom prepare_data.py")

    if not 0 < args.fraction <= 1:
        raise SystemExit("--fraction musi być większe od 0 i nie większe niż 1")
    train_data = sample_data(args.data, args.fraction) if args.fraction < 1 else args.data

    device = 0 if torch.cuda.is_available() else "cpu"
    print("Trening na:", torch.cuda.get_device_name(0) if device == 0 else "CPU (będzie wolno)")

    model = YOLO(args.model)
    model.train(
        data=str(train_data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        patience=20,                      # stop, gdy przez 20 epok brak poprawy
        project=str(ROOT / "runs"),
        name="lodowka",
    )

    best = Path(model.trainer.best)
    TRAINED_MODEL.parent.mkdir(exist_ok=True)
    shutil.copy2(best, TRAINED_MODEL)

    metrics = YOLO(str(TRAINED_MODEL)).val(
        data=str(args.data.resolve()), imgsz=args.imgsz, device=device,
        project=str(ROOT / "runs"), name="walidacja")
    print(f"\nmAP50: {metrics.box.map50:.3f}   mAP50-95: {metrics.box.map:.3f}")
    print(f"Model zapisany w: {TRAINED_MODEL}")
    print(f"Wykresy i macierz pomyłek: {best.parent.parent}")


if __name__ == "__main__":
    main()
