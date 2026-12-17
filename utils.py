import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score


TRAIN_DIR = Path("data/splits/train")
VAL_DIR = Path("data/splits/val")
TEST_DIR = Path("data/splits/test")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")
EMBEDDING_DIR = Path("data/embeddings")


RANDOM_SEED = 42


def get_class_names():
    """Return all class names in a fixed order."""

    return sorted(file_path.stem for file_path in TRAIN_DIR.glob("*.npy"))


def load_data(data_dir, class_names):
    """Load images and their class labels."""

    images = []
    labels = []

    for class_id, class_name in enumerate(class_names):
        data = np.load(data_dir / f"{class_name}.npy")

        images.append(data)
        labels.append(np.full(len(data), class_id, dtype=np.int64))

    X = np.concatenate(images, axis=0)
    y = np.concatenate(labels, axis=0)

    # Normalize pixel values from 0-255 to 0-1
    X = X.astype(np.float32) / 255.0

    return X, y


def evaluate(model, X, y, class_names):
    """Evaluate a model and measure its inference time."""

    start = time.perf_counter()
    y_pred = model.predict(X)
    inference_time = time.perf_counter() - start

    print(
        classification_report(
            y, y_pred, target_names=class_names, zero_division=0
        )
    )

    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1_macro": float(f1_score(y, y_pred, average="macro")),
        "inference_ms_per_image": inference_time / len(X) * 1000,
    }


def save_results(name, results):
    """Save evaluation results as a JSON file."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"{name}.json"

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)

    print(f"Results saved to {output_path}")


def load_features(split, features, class_names):
    """Load raw pixels or CNN embeddings for one split (train/val/test)."""

    if features == "raw":
        split_dirs = {"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR}
        return load_data(split_dirs[split], class_names)

    data = np.load(EMBEDDING_DIR / f"{split}.npz")
    return data["X"], data["y"]