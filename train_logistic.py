import time
import joblib
from sklearn.linear_model import LogisticRegression

from utils import (
    MODEL_DIR, RANDOM_SEED, TRAIN_DIR, VAL_DIR,
    evaluate, get_class_names, load_data, save_results,
)


def main():
    """Train, evaluate, and save the logistic regression model."""

    class_names = get_class_names()

    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X_val, y_val = load_data(VAL_DIR, class_names)

    print(f"Classes: {len(class_names)}")
    print(f"Training images: {len(X_train)}")
    print(f"Validation images: {len(X_val)}")

    model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)

    # Train the model and measure the training time
    print("\nTraining started...")
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start
    print(f"Training finished in {train_time:.1f} s")

    # Evaluate on validation data
    results = evaluate(model, X_val, y_val, class_names)
    results["train_time_s"] = train_time

    print(f"Validation Accuracy: {results['accuracy']:.2%}")

    save_results("logistic_raw", results)

    # Save the trained model and class names
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "class_names": class_names},
        MODEL_DIR / "logistic_raw.joblib",
    )
    print("Model saved to models/logistic_raw.joblib")


if __name__ == "__main__":
    main()