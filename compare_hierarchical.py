import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from cnn_model import DrawCNN
from similarity_search import find_top_k, show_image
from train_hierarchical import HIERARCHICAL_PATH
from utils import (
    MODEL_DIR, RANDOM_SEED, TEST_DIR, TRAIN_DIR, VAL_DIR,
    get_class_names, load_data, save_results,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SPLITS = {"val": VAL_DIR, "test": TEST_DIR}
FIGURES_DIR = Path("figures")
TOP_K = 3

# German labels for the poster figure
LABELS = {"direct": "Direkt", "hierarchical": "Hierarchisch"}


def load_model(state, num_classes):
    """Build a DrawCNN and load trained weights into it."""
    model = DrawCNN(num_classes=num_classes)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


@torch.no_grad()
def run(model, X, batch_size=1024):
    """Return class probabilities and 512-dim embeddings for all images."""
    probabilities, embeddings = [], []
    for start in range(0, len(X), batch_size):
        batch = torch.from_numpy(X[start:start + batch_size]).view(-1, 1, 28, 28).to(DEVICE)
        embedding = model.embed(batch)
        probabilities.append(torch.softmax(model.classifier(embedding), dim=1).cpu().numpy())
        embeddings.append(embedding.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(embeddings)


class Direct:
    """Approach 1: one CNN predicts all 15 classes directly."""

    def __init__(self):
        checkpoint = torch.load(MODEL_DIR / "cnn.pt", map_location=DEVICE)
        self.model = load_model(checkpoint["state_dict"], 15)

    def fit_database(self, X_train, y_train):
        _, self.train_embeddings = run(self.model, X_train)
        self.train_ids = np.arange(len(X_train))

    def predict(self, X):
        """15 probabilities per image and its 3 most similar training images."""
        probabilities, embeddings = run(self.model, X)
        similar = self.train_ids[find_top_k(embeddings, self.train_embeddings)]
        return probabilities, similar


class Hierarchical:
    """Approach 2: first the category, then the object inside that category."""

    def __init__(self, class_names):
        checkpoint = torch.load(HIERARCHICAL_PATH, map_location=DEVICE)
        self.categories = checkpoint["categories"]
        self.class_names = class_names
        self.category_model = load_model(checkpoint["states"]["category"], 3)
        self.object_models = {
            category: load_model(checkpoint["states"][category], len(members))
            for category, members in self.categories.items()
        }
        # Position of each category's 5 classes among the 15 classes
        self.ids = {
            category: [class_names.index(name) for name in members]
            for category, members in self.categories.items()
        }

    def fit_database(self, X_train, y_train):
        """Embeddings of each category's training images, from its object CNN."""
        self.database = {}
        for category, model in self.object_models.items():
            train_ids = np.flatnonzero(np.isin(y_train, self.ids[category]))
            _, embeddings = run(model, X_train[train_ids])
            self.database[category] = (train_ids, embeddings)

    def predict(self, X):
        """P(object) = P(category) * P(object | category), and 3 similar images."""
        category_probabilities, _ = run(self.category_model, X)
        probabilities = np.zeros((len(X), len(self.class_names)), dtype=np.float32)
        embeddings = {}

        for c, (category, model) in enumerate(self.object_models.items()):
            object_probabilities, embeddings[category] = run(model, X)
            probabilities[:, self.ids[category]] = (
                category_probabilities[:, [c]] * object_probabilities
            )

        # Search only among training images of the predicted category
        predicted_category = category_probabilities.argmax(axis=1)
        similar = np.zeros((len(X), TOP_K), dtype=np.int64)
        for c, category in enumerate(self.object_models):
            rows = np.flatnonzero(predicted_category == c)
            if len(rows):
                train_ids, train_embeddings = self.database[category]
                similar[rows] = train_ids[find_top_k(embeddings[category][rows], train_embeddings)]

        self.category_probabilities = category_probabilities
        return probabilities, similar


def metrics(probabilities, similar, y, y_train, category_of):
    """Everything we compare between the two approaches."""

    predicted = probabilities.argmax(axis=1)
    wrong = predicted != y
    cross_category = category_of[predicted] != category_of[y]
    top3 = np.argsort(-probabilities, axis=1)[:, :3]

    return {
        "accuracy": float((~wrong).mean()),
        "top3_accuracy": float((top3 == y[:, None]).any(axis=1).mean()),
        "category_accuracy": float((category_of[predicted] == category_of[y]).mean()),
        "errors": int(wrong.sum()),
        "errors_within_category": int((wrong & ~cross_category).sum()),
        "errors_across_category": int((wrong & cross_category).sum()),
        "precision_at_3": float((y_train[similar] == y[:, None]).mean()),
    }


def plot_example(i, X, y, X_train, y_train, class_names, results, category_names, hier, split):
    """One drawing; per approach its prediction and its 3 most similar."""

    class_name = class_names[y[i]]
    fig = plt.figure(figsize=(13, 6.4))
    grid = fig.add_gridspec(2, 2 + TOP_K, width_ratios=[1.6, 0.8] + [1] * TOP_K,
                            wspace=0.15, hspace=0.3)

    show_image(fig.add_subplot(grid[:, 0]), X[i], f"Zeichnung: {class_name}",
               frame="black", frame_width=3)

    for row, (label, (probabilities, similar)) in enumerate(results.items()):
        predicted = probabilities[i].argmax()
        text = f"sagt: {class_names[predicted]}\n({probabilities[i, predicted]:.0%})"
        if label == "hierarchical":
            c = hier.category_probabilities[i].argmax()
            text = (f"1. {category_names[c]} ({hier.category_probabilities[i, c]:.0%})\n"
                    f"2. {class_names[predicted]} ({probabilities[i, predicted]:.0%})")

        ax = fig.add_subplot(grid[row, 1])
        ax.axis("off")
        ax.annotate("", xy=(1, 0.5), xytext=(0, 0.5), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", lw=3, color="gray"))
        ax.text(0.5, 0.62, LABELS[label], ha="center", fontsize=16, fontweight="bold",
                transform=ax.transAxes)
        ax.text(0.5, 0.38, text, ha="center", va="top", fontsize=12, fontweight="bold",
                color="green" if predicted == y[i] else "red", transform=ax.transAxes)

        for rank, match in enumerate(similar[i], start=1):
            correct = y_train[match] == y[i]
            color = "green" if correct else "red"
            show_image(fig.add_subplot(grid[row, 1 + rank]), X_train[match],
                       f"{'✓' if correct else '✗'} {class_names[y_train[match]]}",
                       color=color, frame=color, frame_width=4)

    fig.suptitle("Direkt vs. hierarchisch: Vorhersage und 3 ähnlichste Zeichnungen",
                 fontsize=17, fontweight="bold", x=0.6)

    FIGURES_DIR.mkdir(exist_ok=True)
    suffix = "" if split == "val" else f"_{split}"
    output_path = FIGURES_DIR / f"hierarchical_{class_name.replace(' ', '_')}{suffix}.png"
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved to {output_path}")


def main():
    """Compare direct and hierarchical classification + similarity search."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(SPLITS), default="val")
    parser.add_argument("--classes", nargs="+", default=["cat", "airplane"])
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--contrast", action="store_true",
                        help="only drawings where direct is right and hierarchical "
                             "picks the wrong category")
    args = parser.parse_args()

    class_names = get_class_names()
    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X, y = load_data(SPLITS[args.split], class_names)

    hier = Hierarchical(class_names)
    category_names = list(hier.categories)
    category_of = np.zeros(len(class_names), dtype=np.int64)
    for c, category in enumerate(category_names):
        category_of[hier.ids[category]] = c

    results, summary = {}, {}
    for label, approach in {"direct": Direct(), "hierarchical": hier}.items():
        approach.fit_database(X_train, y_train)
        results[label] = approach.predict(X)
        summary[label] = metrics(*results[label], y, y_train, category_of)

    print(f"\n{'':24s}{'Direct':>10s}{'Hierarchical':>14s}")
    for key in summary["direct"]:
        a, b = summary["direct"][key], summary["hierarchical"][key]
        fmt = "{:>10d}{:>14d}" if isinstance(a, int) else "{:>10.2%}{:>14.2%}"
        print(f"{key:24s}" + fmt.format(a, b))

    save_results(f"hierarchical_{args.split}", summary)

    # One random drawing per chosen class for the poster
    rng = np.random.default_rng(args.seed)
    direct_predicted = results["direct"][0].argmax(axis=1)
    hier_category = hier.category_probabilities.argmax(axis=1)

    for class_name in args.classes:
        class_id = class_names.index(class_name)
        candidates = np.flatnonzero(y == class_id)

        if args.contrast:
            # Direct is right, but step 1 of the hierarchy picks the wrong category
            direct_right = direct_predicted[candidates] == class_id
            wrong_category = hier_category[candidates] != category_of[class_id]
            candidates = candidates[direct_right & wrong_category]
            print(f"{class_name}: {len(candidates)} matching examples")

        if len(candidates) == 0:
            print(f"  -> no example for {class_name}, try another class")
            continue

        i = rng.choice(candidates)
        plot_example(i, X, y, X_train, y_train, class_names, results,
                     category_names, hier, args.split)
        print(f"  -> seed {args.seed}, drawing #{i}")


if __name__ == "__main__":
    main()