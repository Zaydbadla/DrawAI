# DrawAI: Was erkennt die KI in deiner Zeichnung?

Live-Skizzenerkennung mit einem CNN. Besucher zeichnen auf einem iPad und auf einem zweiten Bildschirm erscheinen sofort:

- die 3 wahrscheinlichsten Klassen mit Prozentangabe
- die 3 ähnlichsten Zeichnungen aus den Trainingsdaten

Projekt im Modul Advanced AI an der Hochschule Düsseldorf, vorgestellt auf der KI-Con 2027.
Von Zayd Badla.

## Fragestellungen

1. Was bringt mehr: ein besseres Modell oder bessere Merkmale?
   Dafür vergleiche ich rohe Pixel mit CNN-Merkmalen, jeweils mit LogReg, SVM und MLP.
2. Hilft es, erst die Kategorie und dann das Objekt zu bestimmen?
   Dafür vergleiche ich die direkte mit der hierarchischen Klassifikation.

## Daten

[Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) (CC BY 4.0), 28x28 Pixel.
15 Klassen in 3 Kategorien mit je 1 500 Zeichnungen, aufgeteilt in 80 % Training, 10 % Validierung und 10 % Test.

| Vehicles | Household | Animals |
|---|---|---|
| airplane, bicycle, car, sailboat, train | alarm clock, chair, fork, key, table | butterfly, cat, fish, rabbit, snake |

## Ergebnisse (Test-Set, 2 250 Zeichnungen)

| Modell | Pixel | CNN-Merkmale |
|---|---|---|
| Logistische Regression | 63,2 % | 89,2 % |
| SVM linear | 62,9 % | 89,0 % |
| SVM RBF | 80,4 % | 89,5 % |
| MLP | 76,3 % | 88,7 % |
| CNN (läuft in der App) | | 89,0 % (Top 3: 95,5 %) |
| Hierarchisch (4 CNNs) | | 87,2 % |

- Mit den CNN-Merkmalen kommt jedes Modell auf etwa 89 %. Die Merkmale sind also wichtiger als das Modell.
- Bei der Ähnlichkeitssuche (Precision@3) steigt der Wert von 67,3 % mit Pixeln auf 88,7 % mit CNN-Merkmalen.
- Die Hierarchie bringt keinen Vorteil, sie ist sogar etwas schlechter (87,2 % statt 89,0 %, McNemar p = 0,002). Wenn die Kategorie falsch ist, kann der zweite Schritt das nicht mehr korrigieren.
- Eine Zeichnung in der Live-Demo braucht unter 0,1 s, davon das CNN etwa 2 ms.

## Ablauf

Vorbereitung (einmal):

```
prepare_data.py       1 500 Zeichnungen pro Klasse wählen
split_data.py         Aufteilen in Training / Validierung / Test
train_cnn.py          CNN trainieren (Modell in cnn_model.py)
extract_embeddings.py 512 Merkmale pro Zeichnung speichern
```

Live-Demo (bei jeder Zeichnung):

```
app.py                iPad-Seite "/" und Beamer-Seite "/display"
predictor.py          Zeichnung vorbereiten, CNN gibt Top 3 aus
similarity_search.py  3 ähnlichste Zeichnungen (Kosinus-Ähnlichkeit)
```

Vergleiche und Auswertung: `train_logistic.py`, `train_svm.py`, `train_mlp.py`, `train_hierarchical.py`, `compare_hierarchical.py`, `evaluate_all.py`, `mcnemar_test.py`, `measure_latency.py`

## Selbst ausprobieren

```bash
pip install -r requirements.txt
```

1. Die 15 `.npy`-Dateien aus dem Quick-Draw-Datensatz (numpy_bitmap) in `data/raw/` legen, z. B. `cat.npy` oder `alarm clock.npy`.
2. Vorbereiten und trainieren:
   ```bash
   python prepare_data.py
   python split_data.py
   python train_cnn.py
   python extract_embeddings.py
   ```
3. App starten:
   ```bash
   python app.py
   ```
   - iPad: `http://<IP-des-Laptops>:7860/`
   - Beamer: `http://<IP-des-Laptops>:7860/display`

Daten und trainierte Modelle liegen nicht im Repository. Die Ergebnisse aller Läufe stehen in `results/`, das Poster liegt in [poster/DrawAI_Poster.pdf](poster/DrawAI_Poster.pdf).

## Verwendete Bibliotheken

PyTorch, scikit-learn, Gradio, NumPy, Pillow, Matplotlib
