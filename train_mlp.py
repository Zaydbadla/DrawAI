import time

import joblib
from sklearn.neural_network import MLPClassifier

from utils import (
    MODEL_DIR, RANDOM_SEED, TRAIN_DIR, VAL_DIR,
    evaluate, get_class_names, load_data, save_results,
)


def main():
    """Train, evaluate, and save a neural network (MLP) on raw pixels."""

    name = "mlp_raw"
    class_names = get_class_names()

    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X_val, y_val = load_data(VAL_DIR, class_names)

    print(f"Model: {name}")
    print(f"Training images: {len(X_train)}")
    print(f"Validation images: {len(X_val)}")

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        early_stopping=True,
        max_iter=200,
        random_state=RANDOM_SEED,
    )

    print("\nTraining started...")
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start
    print(f"Training finished in {train_time:.1f} s ({model.n_iter_} epochs)")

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