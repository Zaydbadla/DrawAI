from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


TRAIN_DIR = Path("data/splits/train")
VAL_DIR = Path("data/splits/val")
MODEL_DIR = Path("models")

RANDOM_SEED = 42


def load_data(data_dir, class_names):
    """Load images and their class labels."""

    images = []
    labels = []

    for class_id, class_name in enumerate(class_names):
        file_path = data_dir / f"{class_name}.npy"
        data = np.load(file_path)

        images.append(data)
        labels.append(
            np.full(len(data), class_id, dtype=np.int64)
        )

    X = np.concatenate(images, axis=0)
    y = np.concatenate(labels, axis=0)

    # Normalize pixel values from 0-255 to 0-1
    X = X.astype(np.float32) / 255.0

    return X, y


def main():
    """Train, evaluate, and save the logistic regression model."""

    # Get all class names in a fixed order
    class_names = sorted(
        file_path.stem
        for file_path in TRAIN_DIR.glob("*.npy")
    )

    # Load training and validation datasets
    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X_val, y_val = load_data(VAL_DIR, class_names)

    print(f"Classes: {len(class_names)}")
    print(f"Training images: {len(X_train)}")
    print(f"Validation images: {len(X_val)}")

    # Create the logistic regression model
    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_SEED
    )

    # Train the model
    print("\nTraining started...")
    model.fit(X_train, y_train)
    print("Training finished!")

    # Evaluate on validation data
    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    print(f"\nValidation Accuracy: {accuracy:.2%}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_val,
            y_pred,
            target_names=class_names,
            zero_division=0
        )
    )

    # Create the model directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save the trained model and class names
    joblib.dump(
        {
            "model": model,
            "class_names": class_names
        },
        MODEL_DIR / "logistic.joblib"
    )

    print("\nModel saved to models/logistic.joblib")


if __name__ == "__main__":
    main()
