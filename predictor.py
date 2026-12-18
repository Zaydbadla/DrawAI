import numpy as np
import torch
from PIL import Image

from cnn_model import DrawCNN
from similarity_search import find_top_k
from utils import EMBEDDING_DIR, MODEL_DIR, TRAIN_DIR, load_data


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 28
DRAWING_SIZE = 26  # Quick Draw sketches fill about 26 of 28 pixels


def to_quickdraw_format(image):
    """Turn a canvas drawing into a 28x28 image like the Quick Draw data."""

    # Transparent canvas -> white background, then grayscale
    image = Image.fromarray(image).convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    gray = np.array(Image.alpha_composite(background, image).convert("L"))

    # Invert: Quick Draw has white strokes on black
    ink = 255 - gray

    # Crop to the drawing (bounding box)
    rows = np.flatnonzero(ink.max(axis=1) > 20)
    cols = np.flatnonzero(ink.max(axis=0) > 20)
    if len(rows) == 0:
        return None
    ink = ink[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    # Scale the longer side to 26 pixels, keep the aspect ratio
    height, width = ink.shape
    scale = DRAWING_SIZE / max(height, width)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = Image.fromarray(ink).resize(new_size, Image.LANCZOS)

    # Paste it into the center of a black 28x28 image
    result = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    offset = ((IMAGE_SIZE - new_size[0]) // 2, (IMAGE_SIZE - new_size[1]) // 2)
    result.paste(small, offset)

    return np.array(result, dtype=np.float32) / 255.0


def to_display_image(pixels, size=200):
    """Turn a 28x28 image into a large picture: black strokes on white."""

    image = Image.fromarray(255 - (pixels.reshape(28, 28) * 255).astype(np.uint8))
    return image.resize((size, size), Image.LANCZOS)


class Predictor:
    """Loads the CNN once and answers: which class? which similar drawings?"""

    def __init__(self):
        checkpoint = torch.load(MODEL_DIR / "cnn.pt", map_location=DEVICE)
        self.class_names = checkpoint["class_names"]

        self.model = DrawCNN(num_classes=len(self.class_names)).to(DEVICE)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

        # Training drawings: pixels to show, embeddings to search
        self.train_pixels, self.train_labels = load_data(TRAIN_DIR, self.class_names)
        self.train_embeddings = np.load(EMBEDDING_DIR / "train.npz")["X"]

    @torch.no_grad()
    def predict(self, pixels, k=3):
        """Return the top-k classes with probabilities and k similar drawings."""

        x = torch.from_numpy(pixels).reshape(1, 1, 28, 28).to(DEVICE)
        embedding = self.model.embed(x)
        probabilities = torch.softmax(self.model.classifier(embedding), dim=1)[0]

        top_classes = {
            self.class_names[i]: float(probabilities[i])
            for i in probabilities.argsort(descending=True)[:k]
        }

        matches = find_top_k(embedding.cpu().numpy(), self.train_embeddings, k)[0]
        similar = [
            (to_display_image(self.train_pixels[i]), self.class_names[self.train_labels[i]])
            for i in matches
        ]

        return top_classes, similar