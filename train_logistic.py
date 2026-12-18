import argparse
import time

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import (
    MODEL_DIR, RANDOM_SEED,
    evaluate, get_class_names, load_features, save_results,
)


def main():
    """Train, evaluate, and save a logistic regression model."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=["raw", "cnn"], default="raw")
    args = parser.parse_args()

    name = f"logistic_{args.features}"
    class_names = get_class_names()

    X_train, y_train = load_features("train", args.features, class_names)
    X_val, y_val = load_features("val", args.features, class_names)

    print(f"Model: {name}")
    print(f"Training data: {X_train.shape}")
    print(f"Validation data: {X_val.shape}")

    model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)

    # CNN features have very different value ranges -> standardize them
    if args.features == "cnn":
        model = make_pipeline(StandardScaler(), model)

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