# Co jest w lodówce? (Python + YOLO + OpenCV)

## 1. Instalacja
W terminalu PyCharm (na początku wiersza powinno być `(.venv)`):

    pip install -r requirements.txt

## 2. Szybki test
    python main.py

Kliknij **Wybierz zdjęcie**. Przy pierwszym uruchomieniu pobierze się gotowy model
`yolo26n.pt` (potrzebny internet). Zna on tylko kilkanaście "lodówkowych" klas
(butelka, kubek, miska, jabłko, banan, pomarańcza, marchew, brokuł itp.).
Żeby rozpoznawać mleko, jajka, ser itd., trzeba wytrenować własny model.

## 3. Dane do treningu

### Wariant A: gotowy zbiór (najszybciej)
1. Otwórz https://universe.roboflow.com/objectdetectionlearning-4empo/fridgefooddetection-cxnl3
   (zdjęcia składników w lodówce, autor: Karel Cornelis, licencja MIT).
2. Pobierz zbiór w formacie **YOLO** (np. YOLOv8) jako plik zip (może wymagać darmowego konta).
3. `python prepare_data.py C:\sciezka\do\paczki.zip`

### Wariant B: własne zdjęcia
1. Zrób zdjęcia (orientacyjnie od 100 na klasę, różne światło, kąty i ułożenie).
2. Zaznacz produkty ramkami, np. w Label Studio, CVAT lub Roboflow, i wyeksportuj w formacie YOLO.
3. Ułóż pliki tak:

       moje_dane/
         images/zdj1.jpg
         labels/zdj1.txt      # wiersze: klasa x_srodka y_srodka szerokosc wysokosc (0-1)
         classes.txt          # jedna nazwa klasy w wierszu, np. milk

4. `python prepare_data.py moje_dane`

## 4. Trening
    python train.py --epochs 100 --batch 8

* Najlepszy model trafia do `models/best.pt` i `main.py` używa go automatycznie.
* Bez karty NVIDIA trening na CPU może trwać wiele godzin. Można użyć Google Colab
  albo na próbę `--epochs 10 --imgsz 416`.
* Z kartą NVIDIA zainstaluj PyTorch z obsługą CUDA: komendę poda strona
  https://pytorch.org/get-started/locally/
* Brakuje pamięci? Zmniejsz `--batch`.

## 5. Pliki
| Plik | Rola |
|---|---|
| `main.py` | okno aplikacji, zdjęcia i kamera |
| `detector.py` | wykrywanie (YOLO), rysowanie ramek (OpenCV), liczenie produktów |
| `prepare_data.py` | przygotowanie i podział danych (trening / walidacja) |
| `train.py` | trening i ocena modelu (mAP) |

Nazwy na zdjęciu i na liście są po polsku. `prepare_data.py` tłumaczy też nazwy klas
w `data.yaml` i wypisuje je w terminalu. Jeśli któraś została po angielsku, dopisz ją
w `POLISH_NAMES` w `detector.py`. W `classes.txt` można używać polskich znaków.
