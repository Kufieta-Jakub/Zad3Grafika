"""Rozpoznawanie produktów na zdjęciu: YOLO (wykrywanie) + OpenCV (obraz)."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
TRAINED_MODEL = ROOT / "models" / "best.pt"      # powstaje po uruchomieniu train.py
PRETRAINED_MODEL = ROOT / "yolo26n.pt"           # pobiera się sam przy 1. uruchomieniu

# Gotowy model (zbiór COCO) zna 80 klas - zostawiamy tylko te "lodówkowe".
COCO_FRIDGE_CLASSES = {
    "bottle", "wine glass", "cup", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
}

POLISH_NAMES = {
    "apple": "jabłko", "banana": "banan", "beef": "wołowina",
    "blueberries": "borówki", "bottle": "butelka", "bowl": "miska",
    "bread": "chleb", "broccoli": "brokuł", "butter": "masło",
    "cake": "ciasto", "carrot": "marchew", "cheese": "ser",
    "chicken": "kurczak", "chicken_breast": "pierś z kurczaka",
    "chocolate": "czekolada", "corn": "kukurydza", "cup": "kubek",
    "donut": "pączek", "eggs": "jajka", "flour": "mąka",
    "goat_cheese": "ser kozi", "green_beans": "fasolka szparagowa",
    "ground_beef": "mięso mielone", "ham": "szynka",
    "heavy_cream": "śmietanka", "hot dog": "hot dog", "lime": "limonka",
    "milk": "mleko", "mushrooms": "pieczarki", "onion": "cebula",
    "orange": "pomarańcza", "pizza": "pizza", "potato": "ziemniak",
    "sandwich": "kanapka", "shrimp": "krewetki", "spinach": "szpinak",
    "strawberries": "truskawki", "sugar": "cukier",
    "sweet_potato": "batat", "tomato": "pomidor", "wine glass": "kieliszek",
    "blueberry": "borówka",
    "cabbage": "kapusta",
    "capsicum": "papryka",
    "cucumber": "ogórek",
    "egg": "jajko",
    "eggplant": "bakłażan",
    "fresh cream": "świeża śmietana",
    "ginger": "imbir",
    "green chilly": "zielona papryczka chili",
    "green leaves": "zielenina",
    "lemon": "cytryna",
    "meat": "mięso",
    "mushroom": "pieczarka",
    "strawberry": "truskawka",
}


def polish(name: str) -> str:
    """Polska nazwa klasy; nieznane nazwy zostają bez zmian."""
    key = name.strip().lower()
    for variant in (key, key.replace(" ", "_"), key.replace("-", "_")):
        if variant in POLISH_NAMES:
            return POLISH_NAMES[variant]
    return name


@dataclass
class Detection:
    class_id: int
    name: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2)


class FridgeDetector:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = TRAINED_MODEL if TRAINED_MODEL.exists() else PRETRAINED_MODEL
        self.model_path = Path(model_path)
        self.is_pretrained = self.model_path.name == PRETRAINED_MODEL.name
        self.model = YOLO(str(self.model_path))
        self.classes = None
        if self.is_pretrained:
            self.classes = [i for i, n in self.model.names.items()
                            if n in COCO_FRIDGE_CLASSES]

    def detect(self, image: np.ndarray, confidence: float = 0.35) -> list:
        result = self.model.predict(image, conf=confidence,
                                    classes=self.classes, verbose=False)[0]
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0])
            detections.append(Detection(
                class_id=class_id,
                name=result.names[class_id],
                confidence=float(box.conf[0]),
                box=tuple(int(v) for v in box.xyxy[0].tolist()),
            ))
        return detections


def color_for(class_id: int) -> tuple:
    """Stały, wyraźny kolor (BGR) dla każdej klasy."""
    hsv = np.uint8([[[(class_id * 47) % 180, 220, 230]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def load_font(size: int):
    # arial.ttf jest w Windows, DejaVuSans.ttf zwykle w Linuksie
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def draw(image: np.ndarray, detections: list) -> np.ndarray:
    """Zwraca kopię zdjęcia z ramkami i polskimi podpisami."""
    output = image.copy()
    scale = max(output.shape[:2]) / 1000
    thickness = max(1, round(2 * scale))

    for det in detections:
        x1, y1, x2, y2 = det.box
        cv2.rectangle(output, (x1, y1), (x2, y2), color_for(det.class_id), thickness)

    # OpenCV nie rysuje polskich znaków, dlatego tekst dodaje biblioteka Pillow.
    picture = Image.fromarray(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    canvas = ImageDraw.Draw(picture)
    font = load_font(max(12, round(20 * scale)))

    for det in detections:
        x1, y1 = det.box[:2]
        label = f"{polish(det.name)} {det.confidence:.0%}"
        left, top, right, bottom = canvas.textbbox((0, 0), label, font=font)
        width, height = right - left + 6, bottom - top + 6
        y = max(0, y1 - height)
        background = color_for(det.class_id)[::-1]  # BGR -> RGB
        canvas.rectangle((x1, y, x1 + width, y + height), fill=background)
        canvas.text((x1 + 3 - left, y + 3 - top), label, font=font, fill=(0, 0, 0))

    return cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)


def summarize(detections: list) -> list:
    """Lista (polska nazwa, liczba sztuk), od najliczniejszych."""
    counts = Counter(polish(d.name) for d in detections)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def read_image(path) -> np.ndarray:
    # np.fromfile + imdecode działa na Windows także z polskimi znakami w ścieżce
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Nie można odczytać zdjęcia: {path}")
    return image


def save_image(path, image: np.ndarray) -> None:
    path = Path(path)
    ok, buffer = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise ValueError(f"Nie można zapisać zdjęcia: {path}")
    buffer.tofile(str(path))
