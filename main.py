"""Aplikacja okienkowa: rozpoznawanie produktów w lodówce.

Uruchomienie:  python main.py            (potem przycisk "Wybierz zdjęcie")
               python main.py foto.jpg   (od razu analizuje podane zdjęcie)
"""
import sys
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from detector import FridgeDetector, draw, read_image, save_image, summarize

MAX_VIEW = (900, 650)
CAMERA_WINDOW = "Kamera - wyjscie: Q lub Esc"


class App:
    def __init__(self, root: tk.Tk, detector: FridgeDetector):
        self.root = root
        self.detector = detector
        self.image = None
        self.result = None

        root.title("Co jest w lodówce?")
        bar = tk.Frame(root, padx=8, pady=8)
        bar.pack(fill="x")
        tk.Button(bar, text="Wybierz zdjęcie", command=self.open_file).pack(side="left")
        tk.Button(bar, text="Zapisz wynik", command=self.save_result).pack(side="left", padx=6)
        tk.Button(bar, text="Kamera", command=self.camera).pack(side="left")
        tk.Label(bar, text="Min. pewność:").pack(side="left", padx=(20, 4))
        self.confidence = tk.DoubleVar(value=0.35)
        slider = tk.Scale(bar, from_=0.05, to=0.95, resolution=0.05, orient="horizontal",
                          length=180, variable=self.confidence)
        slider.pack(side="left")
        slider.bind("<ButtonRelease-1>", lambda _event: self.analyze())

        body = tk.Frame(root, padx=8)
        body.pack(fill="both", expand=True)
        self.view = tk.Label(body, text="Wybierz zdjęcie lodówki", width=80, height=25,
                             bg="#222", fg="#ddd")
        self.view.pack(side="left", fill="both", expand=True)

        side = tk.Frame(body, padx=8)
        side.pack(side="right", fill="y")
        tk.Label(side, text="Wykryte produkty", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.products = tk.Listbox(side, width=30, font=("Segoe UI", 11))
        self.products.pack(fill="y", expand=True)

        model_info = ("Model: gotowy YOLO26n (mało klas) - wytrenuj własny: train.py"
                      if detector.is_pretrained else f"Model: {detector.model_path.name}")
        tk.Label(root, text=model_info, anchor="w", padx=8, pady=4).pack(fill="x")

    def open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Zdjęcia", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Wszystkie", "*.*")])
        if path:
            self.load(path)

    def load(self, path):
        try:
            self.image = read_image(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Błąd", str(error))
            return
        self.analyze()

    def analyze(self):
        if self.image is None:
            return
        detections = self.detector.detect(self.image, self.confidence.get())
        self.result = draw(self.image, detections)

        self.products.delete(0, "end")
        for name, count in summarize(detections):
            self.products.insert("end", f"{name}: {count}")
        if not detections:
            self.products.insert("end", "Nic nie wykryto")

        picture = Image.fromarray(cv2.cvtColor(self.result, cv2.COLOR_BGR2RGB))
        picture.thumbnail(MAX_VIEW)
        photo = ImageTk.PhotoImage(picture)
        self.view.configure(image=photo, text="", width=picture.width, height=picture.height)
        self.view.image = photo  # bez tej referencji Tkinter usunąłby obraz

    def save_result(self):
        if self.result is None:
            messagebox.showinfo("Zapis", "Najpierw wybierz zdjęcie.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg", filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if path:
            try:
                save_image(path, self.result)
            except (OSError, ValueError, cv2.error) as error:
                messagebox.showerror("Błąd", str(error))

    def camera(self):
        capture = cv2.VideoCapture(0)
        if not capture.isOpened():
            messagebox.showerror("Kamera", "Nie udało się otworzyć kamery.")
            return
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                detections = self.detector.detect(frame, self.confidence.get())
                cv2.imshow(CAMERA_WINDOW, draw(frame, detections))
                key = cv2.waitKey(1) & 0xFF
                closed = cv2.getWindowProperty(CAMERA_WINDOW, cv2.WND_PROP_VISIBLE) < 1
                if key in (ord("q"), 27) or closed:
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()


def main():
    root = tk.Tk()
    try:
        detector = FridgeDetector()
    except Exception as error:  # np. brak internetu przy pierwszym pobraniu modelu
        root.withdraw()
        messagebox.showerror("Nie można wczytać modelu", str(error))
        raise SystemExit(1)
    app = App(root, detector)
    if len(sys.argv) > 1:
        app.load(sys.argv[1])
    root.mainloop()


if __name__ == "__main__":
    main()
