import time

import gradio as gr
import numpy as np
from PIL import Image, UnidentifiedImageError

from predictor import Predictor, to_display_image, to_quickdraw_format


# Load the model once at startup
predictor = Predictor()

# Latest result, shared between iPad and beamer
latest_result = {"version": 0}

# iPad: no scrolling while drawing, compact button
# Beamer: everything 70 % larger
CSS = """
#canvas, #canvas canvas { touch-action: none; }
body { overscroll-behavior: none; }
#send button, #send { font-size: 12px; min-height: 36px; }
#title, #title * { font-size: 12px; }
#display { zoom: 1.7; }
"""


def load_image(file, attempts=10):
    """Opens the uploaded drawing, waits if the upload is not finished yet."""

    for _ in range(attempts):
        try:
            with Image.open(file["path"]) as image:
                return np.array(image.convert("RGBA"))
        except (OSError, UnidentifiedImageError):
            time.sleep(0.2)

    return None


def receive_drawing(data):
    """Receives the drawing from the iPad and lets the CNN predict it."""

    if not data:
        return "Please draw something first!"

    # The composite is the finished drawing; fall back to the drawn layer
    file = data.get("composite") or (data.get("layers") or [None])[0]
    if file is None:
        return "Please draw something first!"

    image = load_image(file)
    if image is None:
        return "Upload failed – please press Send again."

    pixels = to_quickdraw_format(image)
    if pixels is None:
        return "Please draw something first!"

    top_classes, similar = predictor.predict(pixels)

    latest_result.update(
        version=latest_result["version"] + 1,
        drawing=to_display_image(pixels),
        classes=top_classes,
        similar=similar,
    )

    return "Sent – look at the screen!"


def update_display(seen_version):
    """Shows the newest result on the beamer, only if something changed."""

    if latest_result["version"] == seen_version:
        return [gr.skip()] * 5 + [seen_version]

    # Each similar drawing gets its class name as label
    similar = [
        gr.Image(value=image, label=name)
        for image, name in latest_result["similar"]
    ]

    return [
        latest_result["drawing"],
        latest_result["classes"],
        *similar,
        latest_result["version"],
    ]


with gr.Blocks(title="DrawAI") as demo:

    # Page 1 (iPad): http://<laptop-ip>:7860/
    with gr.Row(equal_height=True):
        gr.Markdown("Draw something!", elem_id="title")
        send_button = gr.Button("Send", variant="primary", elem_id="send")

    status = gr.Markdown()

    sketchpad = gr.Sketchpad(
        elem_id="canvas",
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

    send_button.click(
        fn=receive_drawing,
        inputs=sketchpad,
        outputs=status,
        preprocess=False,
    )


# Page 2 (beamer): http://localhost:7860/display
with demo.route("Display", "/display"):
    with gr.Column(elem_id="display"):
        gr.Markdown("# DrawAI")

        with gr.Row():
            model_input = gr.Image(
                label="What the AI sees (28×28)",
                height=220,
                width=220,
                buttons=[],
            )
            prediction = gr.Label(
                label="The AI thinks this is …", num_top_classes=3
            )

        gr.Markdown("### The 3 most similar drawings from the training data")

        with gr.Row():
            similar_images = [
                gr.Image(height=200, width=200, buttons=[]) for _ in range(3)
            ]

    seen_version = gr.State(0)
    timer = gr.Timer(1.0)
    timer.tick(
        fn=update_display,
        inputs=seen_version,
        outputs=[model_input, prediction, *similar_images, seen_version],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, css=CSS)