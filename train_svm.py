import argparse
import time

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC, LinearSVC

from utils import (
    MODEL_DIR, RANDOM_SEED, TRAIN_DIR, VAL_DIR,
    evaluate, get_class_names, load_data, save_results,
)


def build_model(kernel):
    """Create a linear or RBF SVM that can output probabilities."""

    if kernel == "linear":
        return CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000, random_state=RANDOM_SEED),
            cv=3,
        )

    return CalibratedClassifierCV(
        SVC(kernel="rbf", C=10, gamma="scale", random_state=RANDOM_SEED),
        ensemble=False,
    )


def main():
    """Train, evaluate, and save an SVM model."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", choices=["linear", "rbf"], default="linear")
    args = parser.parse_args()

    name = f"svm_{args.kernel}_raw"
    class_names = get_class_names()

    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X_val, y_val = load_data(VAL_DIR, class_names)

    print(f"Model: {name}")
    print(f"Training images: {len(X_train)}")
    print(f"Validation images: {len(X_val)}")

    model = build_model(args.kernel)

    print("\nTraining started...")
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start
    print(f"Training finished in {train_time:.1f} s")

    results = evaluate(model, X_val, y_val, class_names)
    results["train_time_s"] = train_time

    print(f"Validation Accuracy: {results['accuracy']:.2%}")

    save_results(name, results)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "class_names": class_names},
        MODEL_DIR / f"{name}.joblib",
    )
    print(f"Model saved to models/{name}.joblib")


if __name__ == "__main__":
    main()