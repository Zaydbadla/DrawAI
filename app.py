import time

import gradio as gr
import numpy as np
from PIL import Image, UnidentifiedImageError

from predictor import Predictor, to_display_image, to_quickdraw_format


# Load the model once at startup
predictor = Predictor()

# Latest result, shared between iPad and beamer
letztes_ergebnis = {"version": 0}

# iPad: no scrolling while drawing, compact button
# Beamer: everything 70 % larger
CSS = """
#zeichenflaeche, #zeichenflaeche canvas { touch-action: none; }
body { overscroll-behavior: none; }
#senden button, #senden { font-size: 12px; min-height: 36px; }
#titel, #titel * { font-size: 12px; }
#anzeige { zoom: 1.7; }
"""


def bild_laden(datei, versuche=10):
    """Opens the uploaded drawing, waits if the upload is not finished yet."""

    for _ in range(versuche):
        try:
            with Image.open(datei["path"]) as bild:
                return np.array(bild.convert("RGBA"))
        except (OSError, UnidentifiedImageError):
            time.sleep(0.2)

    return None


def zeichnung_empfangen(daten):
    """Receives the drawing from the iPad and lets the CNN predict it."""

    if not daten:
        return "Please draw something first!"

    # The composite is the finished drawing; fall back to the drawn layer
    datei = daten.get("composite") or (daten.get("layers") or [None])[0]
    if datei is None:
        return "Please draw something first!"

    bild = bild_laden(datei)
    if bild is None:
        return "Upload failed – please press Send again."

    pixels = to_quickdraw_format(bild)
    if pixels is None:
        return "Please draw something first!"

    top_klassen, aehnliche = predictor.predict(pixels)

    letztes_ergebnis.update(
        version=letztes_ergebnis["version"] + 1,
        zeichnung=to_display_image(pixels),
        klassen=top_klassen,
        aehnliche=aehnliche,
    )

    return "Sent – look at the screen!"


def anzeige_aktualisieren(gesehene_version):
    """Shows the newest result on the beamer, only if something changed."""

    if letztes_ergebnis["version"] == gesehene_version:
        return [gr.skip()] * 5 + [gesehene_version]

    # Each similar drawing gets its class name as label
    aehnliche = [
        gr.Image(value=bild, label=name)
        for bild, name in letztes_ergebnis["aehnliche"]
    ]

    return [
        letztes_ergebnis["zeichnung"],
        letztes_ergebnis["klassen"],
        *aehnliche,
        letztes_ergebnis["version"],
    ]


with gr.Blocks(title="DrawAI") as demo:

    # Page 1 (iPad): http://<laptop-ip>:7860/
    with gr.Row(equal_height=True):
        gr.Markdown("Draw something!", elem_id="titel")
        senden = gr.Button("Send", variant="primary", elem_id="senden")

    status = gr.Markdown()

    zeichnung = gr.Sketchpad(
        elem_id="zeichenflaeche",
        show_label=False,
        type="numpy",
        canvas_size=(600, 600),
        fixed_canvas=True,
        height="85vh",
        layers=False,
        transforms=(),
        brush=gr.Brush(default_size=12, colors=["#000000"], color_mode="fixed"),
        eraser=gr.Eraser(default_size=30),
    )

    senden.click(
        fn=zeichnung_empfangen,
        inputs=zeichnung,
        outputs=status,
        preprocess=False,
    )


# Page 2 (beamer): http://localhost:7860/display
with demo.route("Display", "/display"):
    with gr.Column(elem_id="anzeige"):
        gr.Markdown("# DrawAI")

        with gr.Row():
            ki_bild = gr.Image(
                label="What the AI sees (28×28)",
                height=220,
                width=220,
                buttons=[],
            )
            vorhersage = gr.Label(
                label="The AI thinks this is …", num_top_classes=3
            )

        gr.Markdown("### The 3 most similar drawings from the training data")

        with gr.Row():
            aehnliche_bilder = [
                gr.Image(height=200, width=200, buttons=[]) for _ in range(3)
            ]

    gesehene_version = gr.State(0)
    timer = gr.Timer(1.0)
    timer.tick(
        fn=anzeige_aktualisieren,
        inputs=gesehene_version,
        outputs=[ki_bild, vorhersage, *aehnliche_bilder, gesehene_version],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, css=CSS)