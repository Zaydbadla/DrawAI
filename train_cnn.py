import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cnn_model import DrawCNN
from utils import (
    MODEL_DIR, RANDOM_SEED, TRAIN_DIR, VAL_DIR,
    evaluate, get_class_names, load_data, save_results,
)


EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.001

# Use the graphics card if available, otherwise the CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_tensor(X):
    """Reshape flat pixel rows (N, 784) into images (N, 1, 28, 28)."""
    return torch.from_numpy(X).view(-1, 1, 28, 28)


class TorchPredictor:
    """Give the CNN a predict() method so utils.evaluate works."""

    def __init__(self, model):
        self.model = model

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(to_tensor(X).to(DEVICE))
            return outputs.argmax(dim=1).cpu().numpy()


def main():
    """Train, evaluate, and save the CNN."""

    torch.manual_seed(RANDOM_SEED)
    print(f"Device: {DEVICE}")

    class_names = get_class_names()
    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X_val, y_val = load_data(VAL_DIR, class_names)

    train_loader = DataLoader(
        TensorDataset(to_tensor(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    X_val_t = to_tensor(X_val).to(DEVICE)
    y_val_t = torch.from_numpy(y_val).to(DEVICE)

    model = DrawCNN(num_classes=len(class_names)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_acc = 0.0
    best_epoch = 0
    best_state = None

    print("Training started...")
    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        # Training: prediction -> loss -> backprop -> update weights
        model.train()
        total_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)

        train_loss = total_loss / len(X_train)

        # Validation: how good is the model on unseen images?
        model.eval()
        with torch.no_grad():
            outputs = model(X_val_t)
            val_loss = loss_fn(outputs, y_val_t).item()
            val_acc = (outputs.argmax(dim=1) == y_val_t).float().mean().item()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })
        print(
            f"Epoch {epoch:2d}/{EPOCHS}  "
            f"train_loss={train_loss:.3f}  "
            f"val_loss={val_loss:.3f}  "
            f"val_acc={val_acc:.2%}"
        )


        # Keep the best model seen so far (copied to the CPU)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

    train_time = time.perf_counter() - start
    print(f"\nTraining finished in {train_time:.1f} s (best epoch: {best_epoch})")

    # Evaluate the best model
    model.load_state_dict(best_state)
    results = evaluate(TorchPredictor(model), X_val, y_val, class_names)
    results["train_time_s"] = train_time
    results["best_epoch"] = best_epoch
    results["device"] = str(DEVICE)

    print(f"Validation Accuracy: {results['accuracy']:.2%}")

    save_results("cnn", results)
    save_results("cnn_history", history)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "class_names": class_names},
        MODEL_DIR / "cnn.pt",
    )
    print("Model saved to models/cnn.pt")


if __name__ == "__main__":
    main()