import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils import RANDOM_SEED, get_class_names, load_features, save_results


TOP_K = 3
METHODS = {"raw": "Pixel", "cnn": "CNN"}
FIGURES_DIR = Path("figures")


def normalize(X):
    """Scale every vector to length 1, so a dot product = cosine similarity."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def find_top_k(queries, database, k=TOP_K):
    """Return the indices of the k most similar database images per query."""
    similarity = normalize(queries) @ normalize(database).T
    return np.argsort(-similarity, axis=1)[:, :k]


def show_image(ax, pixels, title, color):
    """Draw one sketch large and smooth, black strokes on white."""
    ax.imshow(
        pixels.reshape(28, 28),
        cmap="gray_r",
        vmin=0,
        vmax=1,
        interpolation="lanczos",
    )
    ax.set_title(title, color=color, fontsize=16, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("lightgray")


def plot_example(class_name, query, class_names, X_train, y_train, X_val, top):
    """One drawing and its 3 most similar training drawings per method."""

    fig, axes = plt.subplots(
        len(METHODS), 1 + TOP_K, figsize=(3 * (1 + TOP_K), 3.4 * len(METHODS))
    )

    for row, (method, label) in enumerate(METHODS.items()):
        show_image(axes[row, 0], X_val[query], "Zeichnung", "black")
        axes[row, 0].set_ylabel(label, fontsize=20, fontweight="bold")

        for rank, match in enumerate(top[method][query], start=1):
            correct = class_names[y_train[match]] == class_name
            show_image(
                axes[row, rank],
                X_train[match],
                f"{rank}. {class_names[y_train[match]]}",
                "green" if correct else "red",
            )

    fig.tight_layout()

    FIGURES_DIR.mkdir(exist_ok=True)
    output_path = FIGURES_DIR / f"similar_{class_name.replace(' ', '_')}.png"
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Figure saved to {output_path}")


def main():
    """Compare pixel and CNN similarity search and plot chosen examples."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="+", default=["cat", "fish"])
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    class_names = get_class_names()
    X_train_raw, y_train = load_features("train", "raw", class_names)
    X_val_raw, y_val = load_features("val", "raw", class_names)

    results = {}
    top = {}

    for method, label in METHODS.items():
        X_train, y_check = load_features("train", method, class_names)
        X_val, _ = load_features("val", method, class_names)
        assert np.array_equal(y_check, y_train), "Label order does not match"

        top[method] = find_top_k(X_val, X_train)

        # Precision@3: share of the 3 found images with the correct class
        hits = y_train[top[method]] == y_val[:, None]
        per_class = {
            name: float(hits[y_val == i].mean())
            for i, name in enumerate(class_names)
        }
        results[method] = {
            "precision_at_3": float(hits.mean()),
            "per_class": per_class,
        }
        print(f"{label:6s} Precision@{TOP_K}: {hits.mean():.2%}")

    save_results("similarity", results)

    # One random validation drawing per chosen class
    rng = np.random.default_rng(args.seed)
    for class_name in args.classes:
        class_id = class_names.index(class_name)
        query = rng.choice(np.flatnonzero(y_val == class_id))
        plot_example(class_name, query, class_names, X_train_raw, y_train, X_val_raw, top)


if __name__ == "__main__":
    main()