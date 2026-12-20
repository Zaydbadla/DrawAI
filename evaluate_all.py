import csv
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch, Patch
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    precision_recall_fscore_support, top_k_accuracy_score,
)

from compare_hierarchical import DEVICE, Hierarchical, load_model, run
from similarity_search import find_top_k, show_image
from train_hierarchical import CATEGORIES
from utils import (
    MODEL_DIR, RESULTS_DIR, TEST_DIR, TRAIN_DIR, VAL_DIR,
    get_class_names, load_data, load_features, save_results,
)


FIGURES_DIR = Path("figures")
PIXEL_COLOR = "#9E9E9E"
CNN_COLOR = "#1F77B4"

# Classic models: file prefix -> name on the poster
CLASSIFIERS = {
    "logistic": "LogReg",
    "svm_linear": "SVM linear",
    "svm_rbf": "SVM RBF",
    "mlp": "MLP",
}
FEATURES = {"raw": "Pixel", "cnn": "CNN-Merkmale"}

# Names for the poster
CATEGORY_LABELS = {"vehicle": "Vehicles", "household": "Household", "animal": "Animals"}
CLASS_LABELS_DE = {
    "airplane": "Flugzeug", "bicycle": "Fahrrad", "car": "Auto",
    "sailboat": "Segelboot", "train": "Zug",
    "alarm clock": "Wecker", "chair": "Stuhl", "fork": "Gabel",
    "key": "Schlüssel", "table": "Tisch",
    "butterfly": "Schmetterling", "cat": "Katze", "fish": "Fisch",
    "rabbit": "Hase", "snake": "Schlange",
}
# One color per category: (frame and text, light background)
CATEGORY_COLORS = {
    "vehicle": ("#E07B00", "#FFF1E0"),
    "household": ("#00897B", "#E0F2F1"),
    "animal": ("#8E44AD", "#F3E8F8"),
}
# Train / val / test: light to dark blue
SPLIT_LABELS = {"train": "Training", "val": "Validierung", "test": "Test"}
SPLIT_COLORS = {"train": "#C6DBEF", "val": "#6BAED6", "test": "#08519C"}
# Strengths and weaknesses per class
STRONG, MEDIUM, WEAK = "#2E7D32", "#F9A825", "#C62828"


def timed(function, *args):
    """Run a function and return its result and the seconds it took."""
    start = time.perf_counter()
    result = function(*args)
    return result, time.perf_counter() - start


def score(probabilities, y, seconds):
    """All test metrics for one model."""
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "top3_accuracy": float(top_k_accuracy_score(
            y, probabilities, k=3, labels=np.arange(probabilities.shape[1])
        )),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "inference_ms_per_image": seconds / len(y) * 1000,
    }


def split_metrics(probabilities, y):
    """Accuracy, top-3, macro-F1 and cross-entropy loss for one data split."""
    metrics = score(probabilities, y, seconds=0)
    del metrics["inference_ms_per_image"]
    true_probability = probabilities[np.arange(len(y)), y]
    metrics["loss"] = float(-np.log(np.clip(true_probability, 1e-12, None)).mean())
    return metrics


def per_class_accuracy(probabilities, y, num_classes):
    """Share of correctly recognized drawings for each class, in percent."""
    predicted = probabilities.argmax(axis=1)
    return np.array([(predicted[y == c] == c).mean() for c in range(num_classes)]) * 100


def percent(value):
    """0.8902 -> '89,0 %' (German decimal comma)."""
    return f"{value * 100:.1f} %".replace(".", ",")


def save_figure(fig, name, tight=True):
    """Save a figure for the poster (300 dpi, white background)."""
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight" if tight else None)
    plt.close(fig)
    print(f"Figure saved to {path}")


def plot_examples(X, y, probabilities, class_names):
    """The 15 things a visitor can draw: one clear example each, grouped by category."""
    predicted = probabilities.argmax(axis=1)
    fig, axes = plt.subplots(5, 3, figsize=(9, 15))
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.03, top=0.88,
                        wspace=0.35, hspace=0.35)

    for col, (category, members) in enumerate(CATEGORIES.items()):
        color, fill = CATEGORY_COLORS[category]

        for row, name in enumerate(members):
            # The drawing the CNN recognizes most confidently = a typical example
            class_id = class_names.index(name)
            correct = np.flatnonzero((y == class_id) & (predicted == class_id))
            i = correct[probabilities[correct, class_id].argmax()]
            show_image(axes[row, col], X[i], CLASS_LABELS_DE[name],
                       color=color, frame=color, frame_width=3)

        # Colored box behind the column, category name on top
        top, bottom = axes[0, col].get_position(), axes[-1, col].get_position()
        fig.patches.append(FancyBboxPatch(
            (bottom.x0 - 0.03, bottom.y0 - 0.02),
            top.x1 - top.x0 + 0.06, top.y1 - bottom.y0 + 0.085,
            boxstyle="round,pad=0,rounding_size=0.02", transform=fig.transFigure,
            facecolor=fill, edgecolor=color, linewidth=3, zorder=-1,
        ))
        fig.text((top.x0 + top.x1) / 2, top.y1 + 0.03, CATEGORY_LABELS[category],
                 ha="center", fontsize=22, fontweight="bold", color=color)

    fig.suptitle("Diese 15 Dinge erkennt die KI", fontsize=26, fontweight="bold", y=0.97)
    save_figure(fig, "poster_examples", tight=False)


def plot_accuracy_bars(results):
    """Main poster figure: pixels vs. CNN features for each classifier."""
    labels = list(CLASSIFIERS.values())
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 6))

    for offset, (feature_label, color) in zip(
        (-width / 2, width / 2),
        ((FEATURES["raw"], PIXEL_COLOR), (FEATURES["cnn"], CNN_COLOR)),
    ):
        values = [results[f"{label} ({feature_label})"]["accuracy"] for label in labels]
        bars = ax.bar(x + offset, [v * 100 for v in values], width,
                      label=feature_label, color=color)
        ax.bar_label(bars, labels=[percent(v) for v in values], fontsize=12, padding=3)

    ax.axhline(results["CNN (Ende-zu-Ende)"]["accuracy"] * 100, color="black",
               linestyle="--", linewidth=1.5, label="CNN (Ende-zu-Ende)")

    ax.set_xticks(x, labels, fontsize=14)
    ax.set_ylabel("Test-Accuracy (%)", fontsize=14)
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3,
              fontsize=12, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Test-Accuracy: Pixel vs. CNN-Merkmale", fontsize=17, fontweight="bold")
    save_figure(fig, "poster_accuracy")


def plot_cnn_overview(splits, val_probabilities, y_val, test_probabilities, y_test, class_names):
    """Left: train vs. val vs. test. Right: strengths and weaknesses per class."""
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.35}
    )

    # Left: accuracy per data split
    names = list(SPLIT_LABELS)
    x = np.arange(len(names))
    accuracy = [splits[s]["accuracy"] for s in names]
    bars = ax_left.bar(x, [a * 100 for a in accuracy], 0.6,
                       color=[SPLIT_COLORS[s] for s in names])
    ax_left.bar_label(bars, labels=[percent(a) for a in accuracy],
                      fontsize=17, fontweight="bold", padding=4)

    # The two messages: overfitting on train, val and test agree
    ax_left.text(0, 112, "Overfitting", ha="center",
                 fontsize=13, fontweight="bold", color=MEDIUM)
    ax_left.text(1.5, 112, "Validierung ≈ Test\n→ zuverlässig", ha="center",
                 fontsize=13, fontweight="bold", color=STRONG)

    ax_left.set_xticks(x, [SPLIT_LABELS[s] for s in names], fontsize=14)
    ax_left.set_yticks(range(0, 101, 20))
    ax_left.set_ylim(0, 125)
    ax_left.set_ylabel("Accuracy (%)", fontsize=14)
    ax_left.spines[["top", "right"]].set_visible(False)
    ax_left.set_title("Training vs. Validierung vs. Test", fontsize=16, fontweight="bold")

    # Right: accuracy per class on val + test together (300 drawings per class)
    y_all = np.concatenate([y_val, y_test])
    per_class = per_class_accuracy(
        np.concatenate([val_probabilities, test_probabilities]), y_all, len(class_names)
    )
    order = np.argsort(per_class)
    values = per_class[order]
    colors = [STRONG if v >= 90 else MEDIUM if v >= 85 else WEAK for v in values]

    bars = ax_right.barh(np.arange(len(order)), values, color=colors)
    ax_right.bar_label(bars, labels=[f"{v:.0f} %" for v in values], fontsize=11, padding=3)
    ax_right.set_yticks(np.arange(len(order)), [class_names[i] for i in order], fontsize=12)
    ax_right.set_xlim(0, 105)
    ax_right.set_xlabel("Richtig erkannt (%)", fontsize=14)
    ax_right.spines[["top", "right"]].set_visible(False)
    ax_right.legend(
        handles=[Patch(color=STRONG, label="≥ 90 %  stark"),
                 Patch(color=MEDIUM, label="85–90 %"),
                 Patch(color=WEAK, label="< 85 %  schwach")],
        loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=12, frameon=False,
    )
    ax_right.set_title("Stärken & Schwächen pro Klasse\n(Validierung + Test, je 300 Zeichnungen)",
                       fontsize=16, fontweight="bold")

    fig.suptitle("Wie gut funktioniert das CNN?", fontsize=20, fontweight="bold", y=1.03)
    save_figure(fig, "poster_cnn_overview")


def plot_confusion_matrix(y, predicted, class_names):
    """Which classes does the CNN mix up?"""
    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(
        y, predicted, display_labels=class_names,
        cmap="Blues", colorbar=False, xticks_rotation=45, ax=ax,
    )
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.set_xlabel("Vorhersage des CNN", fontsize=14)
    ax.set_ylabel("Echte Klasse", fontsize=14)
    ax.set_title("Confusion Matrix des CNN (Test-Set)", fontsize=17, fontweight="bold")
    save_figure(fig, "poster_confusion_matrix")


def plot_errors(X, y, probabilities, class_names, count=6):
    """The most frequent mix-ups, each with its most confident wrong example."""
    predicted = probabilities.argmax(axis=1)
    matrix = confusion_matrix(y, predicted)
    np.fill_diagonal(matrix, 0)
    pairs = np.argsort(-matrix, axis=None)[:count]

    fig, axes = plt.subplots(1, count, figsize=(3 * count, 4))
    for ax, (true_id, pred_id) in zip(axes, zip(*np.unravel_index(pairs, matrix.shape))):
        wrong = np.flatnonzero((y == true_id) & (predicted == pred_id))
        i = wrong[probabilities[wrong, pred_id].argmax()]
        show_image(ax, X[i],
                   f"echt: {class_names[true_id]}\nKI: {class_names[pred_id]} "
                   f"({probabilities[i, pred_id]:.0%})",
                   color="red", frame="red", frame_width=3)
        ax.set_xlabel(f"{matrix[true_id, pred_id]}× verwechselt", fontsize=13)

    fig.suptitle("Häufigste Verwechslungen des CNN (Test-Set, je 150 Zeichnungen pro Klasse)",
                 fontsize=19, fontweight="bold")
    save_figure(fig, "poster_errors")


def plot_learning_curve():
    """Training and validation loss of the CNN per epoch."""
    history = json.loads((RESULTS_DIR / "cnn_history.json").read_text())
    best_epoch = json.loads((RESULTS_DIR / "cnn.json").read_text())["best_epoch"]
    epochs = [h["epoch"] for h in history]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(epochs, [h["train_loss"] for h in history], "o-", color=CNN_COLOR, label="Training")
    ax.plot(epochs, [h["val_loss"] for h in history], "o-", color="#FF7F0E", label="Validierung")
    ax.axvline(best_epoch, color="gray", linestyle="--",
               label=f"Gespeichert: Epoche {best_epoch} (beste Val-Accuracy)")

    ax.set_xlabel("Epoche", fontsize=14)
    ax.set_ylabel("Loss", fontsize=14)
    ax.legend(fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Lernkurve des CNN", fontsize=17, fontweight="bold")
    save_figure(fig, "poster_learning_curve")


def main():
    """Evaluate every trained model once on the test set."""

    class_names = get_class_names()
    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X_val, y_val = load_data(VAL_DIR, class_names)
    X_test, y_test = load_data(TEST_DIR, class_names)
    results = {}

    # 1. CNN end-to-end (the model in the app)
    checkpoint = torch.load(MODEL_DIR / "cnn.pt", map_location=DEVICE)
    cnn = load_model(checkpoint["state_dict"], len(class_names))
    run(cnn, X_test[:10])  # warm-up, so the GPU start is not measured
    (cnn_probabilities, _), cnn_seconds = timed(run, cnn, X_test)
    results["CNN (Ende-zu-Ende)"] = score(cnn_probabilities, y_test, cnn_seconds)

    # The same CNN on train, val and test: does it work on new drawings?
    val_probabilities, _ = run(cnn, X_val)
    splits = {
        "train": split_metrics(run(cnn, X_train)[0], y_train),
        "val": split_metrics(val_probabilities, y_val),
        "test": split_metrics(cnn_probabilities, y_test),
    }

    # 2. LogReg, SVM and MLP on pixels and on CNN features
    for features, feature_label in FEATURES.items():
        X, y = load_features("test", features, class_names)
        assert np.array_equal(y, y_test), "Label order does not match"

        for key, label in CLASSIFIERS.items():
            model = joblib.load(MODEL_DIR / f"{key}_{features}.joblib")["model"]
            probabilities, seconds = timed(model.predict_proba, X)
            if features == "cnn":
                seconds += cnn_seconds  # these models need the CNN pass first
            results[f"{label} ({feature_label})"] = score(probabilities, y_test, seconds)

    # 3. Hierarchical: category CNN, then object CNN (time includes the similarity search)
    hier = Hierarchical(class_names)
    hier.fit_database(X_train, y_train)
    (hier_probabilities, _), hier_seconds = timed(hier.predict, X_test)
    results["Hierarchisch (4 CNNs)"] = score(hier_probabilities, y_test, hier_seconds)

    # 4. Similarity search: share of the 3 found drawings with the correct class
    similarity = {}
    for features, feature_label in FEATURES.items():
        X_tr, _ = load_features("train", features, class_names)
        X_te, _ = load_features("test", features, class_names)
        top = find_top_k(X_te, X_tr)
        similarity[feature_label] = float((y_train[top] == y_test[:, None]).mean())

    # Print and save all numbers
    print(f"\n{'Modell':30s}{'Acc':>9s}{'Top-3':>9s}{'F1':>8s}{'ms/Bild':>10s}")
    for name, r in results.items():
        print(f"{name:30s}{r['accuracy']:>9.2%}{r['top3_accuracy']:>9.2%}"
              f"{r['f1_macro']:>8.3f}{r['inference_ms_per_image']:>10.3f}")
    for label, value in similarity.items():
        print(f"Ähnlichkeitssuche {label:14s} Precision@3: {value:.2%}")

    print(f"\n{'CNN':14s}{'Acc':>9s}{'Top-3':>9s}{'F1':>8s}{'Loss':>8s}")
    for split, m in splits.items():
        print(f"{SPLIT_LABELS[split]:14s}{m['accuracy']:>9.2%}{m['top3_accuracy']:>9.2%}"
              f"{m['f1_macro']:>8.3f}{m['loss']:>8.3f}")

    save_results("test_summary", {
        "models": results,
        "similarity_precision_at_3": similarity,
        "cnn_splits": splits,
    })

    with open(RESULTS_DIR / "test_summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["model", *next(iter(results.values())).keys()])
        for name, r in results.items():
            writer.writerow([name, *(round(v, 4) for v in r.values())])
    print(f"Results saved to {RESULTS_DIR / 'test_summary.csv'}")

    # Poster figures
    plot_examples(X_test, y_test, cnn_probabilities, class_names)
    plot_accuracy_bars(results)
    plot_cnn_overview(splits, val_probabilities, y_val, cnn_probabilities, y_test, class_names)
    plot_confusion_matrix(y_test, cnn_probabilities.argmax(axis=1), class_names)
    plot_errors(X_test, y_test, cnn_probabilities, class_names)
    plot_learning_curve()


if __name__ == "__main__":
    main()