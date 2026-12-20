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


def show_image(ax, pixels, title="", color="black", frame="lightgray", frame_width=1):
    """Draw one sketch large and smooth, black strokes on white."""
    ax.imshow(
        pixels.reshape(28, 28),
        cmap="gray_r",
        vmin=0,
        vmax=1,
        interpolation="lanczos",
    )
    ax.set_title(title, color=color, fontsize=15, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(frame)
        spine.set_linewidth(frame_width)


def plot_example(class_name, query, class_names, X_train, y_train, X_query, top, split):
    """The drawing once on the left, its 3 most similar per method on the right."""

    fig = plt.figure(figsize=(13, 6.4))
    grid = fig.add_gridspec(
        len(METHODS), 2 + TOP_K, width_ratios=[1.6, 0.55] + [1] * TOP_K,
        wspace=0.15, hspace=0.3,
    )

    # Left: the drawing, large, over both rows
    ax_query = fig.add_subplot(grid[:, 0])
    show_image(ax_query, X_query[query], f"Zeichnung: {class_name}",
               frame="black", frame_width=3)

    for row, (method, label) in enumerate(METHODS.items()):
        # Arrow from the drawing to the matches of this method
        ax_arrow = fig.add_subplot(grid[row, 1])
        ax_arrow.axis("off")
        ax_arrow.annotate("", xy=(1, 0.5), xytext=(0, 0.5),
                          xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="->", lw=3, color="gray"))
        ax_arrow.text(0.5, 0.62, label, ha="center", fontsize=17,
                      fontweight="bold", transform=ax_arrow.transAxes)

        for rank, match in enumerate(top[method][query], start=1):
            correct = class_names[y_train[match]] == class_name
            color = "green" if correct else "red"
            mark = "✓" if correct else "✗"
            show_image(
                fig.add_subplot(grid[row, 1 + rank]),
                X_train[match],
                f"{mark} {class_names[y_train[match]]}",
                color=color,
                frame=color,
                frame_width=4,
            )

    fig.suptitle("Die 3 ähnlichsten Trainingszeichnungen", fontsize=19,
                 fontweight="bold", x=0.62)
    fig.text(0.62, 0.0, "Über jedem Bild: echte Klasse des Trainingsbildes  ·  "
             "✓ = gleiche Klasse wie die Zeichnung", ha="center", fontsize=12,
             color="gray")

    FIGURES_DIR.mkdir(exist_ok=True)
    suffix = "" if split == "val" else f"_{split}"
    output_path = FIGURES_DIR / f"similar_{class_name.replace(' ', '_')}{suffix}.png"
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved to {output_path}")


def main():
    """Compare pixel and CNN similarity search and plot chosen examples."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="+", default=["cat", "fish"])
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--contrast", action="store_true")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    class_names = get_class_names()
    X_train_raw, y_train = load_features("train", "raw", class_names)
    X_query_raw, y_query = load_features(args.split, "raw", class_names)

    results = {}
    top = {}

    for method, label in METHODS.items():
        X_train, y_check = load_features("train", method, class_names)
        X_query, _ = load_features(args.split, method, class_names)
        assert np.array_equal(y_check, y_train), "Label order does not match"

        top[method] = find_top_k(X_query, X_train)

        # Precision@3: share of the 3 found images with the correct class
        hits = y_train[top[method]] == y_query[:, None]
        per_class = {
            name: float(hits[y_query == i].mean())
            for i, name in enumerate(class_names)
        }
        results[method] = {
            "precision_at_3": float(hits.mean()),
            "per_class": per_class,
        }
        print(f"{label:6s} Precision@{TOP_K} ({args.split}): {hits.mean():.2%}")

    save_results("similarity" if args.split == "val" else "similarity_test", results)

    # One random drawing per chosen class
    rng = np.random.default_rng(args.seed)
    for class_name in args.classes:
        class_id = class_names.index(class_name)
        candidates = np.flatnonzero(y_query == class_id)

        if args.contrast:
            # Only drawings where CNN finds 3/3 correct and Pixel at most 1/3
            pixel_hits = (y_train[top["raw"][candidates]] == class_id).sum(axis=1)
            cnn_hits = (y_train[top["cnn"][candidates]] == class_id).sum(axis=1)

            # No almost fully black "blob" drawings among the pixel matches
            filled = X_train_raw.mean(axis=1) > 0.35
            no_blobs = ~filled[top["raw"][candidates]].any(axis=1)

            candidates = candidates[(cnn_hits == 3) & (pixel_hits <= 1) & no_blobs]
            print(f"{class_name}: {len(candidates)} matching examples")

        query = rng.choice(candidates)
        plot_example(class_name, query, class_names, X_train_raw, y_train,
                     X_query_raw, top, args.split)


if __name__ == "__main__":
    main()