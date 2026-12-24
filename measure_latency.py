import json
import time

import numpy as np
import torch

from predictor import DEVICE, Predictor, to_quickdraw_format
from utils import RESULTS_DIR, TEST_DIR, get_class_names, load_data


REPEATS = 100


def timed_ms(function):
    """Return the average time of one call in milliseconds."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(REPEATS):
        function()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / REPEATS * 1000


def make_canvas(pixels):
    """Scale a 28x28 drawing up to a 600x600 canvas like the one from the app."""
    strokes = (pixels.reshape(28, 28) * 255).astype(np.uint8)
    big = np.kron(strokes, np.ones((21, 21), dtype=np.uint8))
    canvas = np.zeros((600, 600, 4), dtype=np.uint8)
    canvas[:588, :588, 3] = big
    return canvas


def main():
    """Measure how long the app needs for one drawing."""

    predictor = Predictor()
    X_test, _ = load_data(TEST_DIR, get_class_names())

    canvas = make_canvas(X_test[0])
    pixels = to_quickdraw_format(canvas)
    x = torch.from_numpy(pixels).reshape(1, 1, 28, 28).to(DEVICE)

    # The first calls are slower, so warm up first
    for _ in range(20):
        predictor.predict(pixels)

    with torch.no_grad():
        cnn_ms = timed_ms(lambda: torch.softmax(predictor.model(x), dim=1).cpu())
    preprocessing_ms = timed_ms(lambda: to_quickdraw_format(canvas))
    full_ms = timed_ms(lambda: predictor.predict(to_quickdraw_format(canvas)))

    print(f"Device: {DEVICE}")
    print(f"CNN: {cnn_ms:.2f} ms")
    print(f"Preprocessing: {preprocessing_ms:.2f} ms")
    print(f"Full request: {full_ms:.2f} ms")

    results = {
        "device": DEVICE,
        "cnn_only_ms": cnn_ms,
        "preprocessing_ms": preprocessing_ms,
        "full_request_ms": full_ms,
    }
    path = RESULTS_DIR / "latency.json"
    path.write_text(json.dumps(results, indent=4))
    print(f"Results saved to {path}")


if __name__ == "__main__":
    main()
