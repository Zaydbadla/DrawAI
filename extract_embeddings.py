import numpy as np
import torch

from cnn_model import DrawCNN
from utils import EMBEDDING_DIR, MODEL_DIR, TEST_DIR, TRAIN_DIR, VAL_DIR, load_data


BATCH_SIZE = 1024
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SPLITS = {"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR}


def load_cnn():
    """Load the trained CNN and its class names."""

    checkpoint = torch.load(MODEL_DIR / "cnn.pt", map_location=DEVICE)
    class_names = checkpoint["class_names"]

    model = DrawCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE).eval()

    return model, class_names


def compute_embeddings(model, X):
    """Send all images through the backbone and return 512-dim vectors."""

    images = torch.from_numpy(X).view(-1, 1, 28, 28)
    chunks = []

    with torch.no_grad():
        for start in range(0, len(images), BATCH_SIZE):
            batch = images[start:start + BATCH_SIZE].to(DEVICE)
            chunks.append(model.embed(batch).cpu().numpy())

    return np.concatenate(chunks)


def main():
    """Extract and save CNN embeddings for train, val, and test."""

    print(f"Device: {DEVICE}")
    model, class_names = load_cnn()
    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

    for split, data_dir in SPLITS.items():
        X, y = load_data(data_dir, class_names)
        embeddings = compute_embeddings(model, X)

        np.savez(EMBEDDING_DIR / f"{split}.npz", X=embeddings, y=y)
        print(f"{split}: {X.shape} -> {embeddings.shape} saved")


if __name__ == "__main__":
    main()