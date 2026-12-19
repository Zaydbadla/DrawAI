import argparse
import time

import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import (
    MODEL_DIR, RANDOM_SEED,
    evaluate, get_class_names, load_features, save_results,
)


def main():
    """Train, evaluate, and save a neural network (MLP) on pixels or CNN features."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=["raw", "cnn"], default="raw")
    args = parser.parse_args()

    name = f"mlp_{args.features}"
    class_names = get_class_names()

    X_train, y_train = load_features("train", args.features, class_names)
    X_val, y_val = load_features("val", args.features, class_names)

    print(f"Model: {name}")
    print(f"Training data: {X_train.shape}")
    print(f"Validation data: {X_val.shape}")

    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        early_stopping=True,
        max_iter=200,
        random_state=RANDOM_SEED,
    )
    model = mlp

    # CNN features have very different value ranges -> standardize them
    if args.features == "cnn":
        model = make_pipeline(StandardScaler(), mlp)

    print("\nTraining started...")
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start
    print(f"Training finished in {train_time:.1f} s ({mlp.n_iter_} epochs)")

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