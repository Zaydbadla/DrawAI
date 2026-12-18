import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cnn_model import DrawCNN
from utils import MODEL_DIR, RANDOM_SEED, TRAIN_DIR, VAL_DIR, get_class_names, load_data


EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HIERARCHICAL_PATH = MODEL_DIR / "hierarchical.pt"

# The 3 categories of the project and their 5 classes each
CATEGORIES = {
    "vehicle": ["airplane", "bicycle", "car", "sailboat", "train"],
    "household": ["alarm clock", "chair", "fork", "key", "table"],
    "animal": ["butterfly", "cat", "fish", "rabbit", "snake"],
}


def to_tensor(X):
    """Reshape flat pixel rows (N, 784) into images (N, 1, 28, 28)."""
    return torch.from_numpy(X).view(-1, 1, 28, 28)


def train_model(X_train, y_train, X_val, y_val, num_classes, name):
    """Train one DrawCNN exactly like train_cnn.py and keep the best epoch."""

    torch.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        TensorDataset(to_tensor(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    X_val_t = to_tensor(X_val).to(DEVICE)
    y_val_t = torch.from_numpy(y_val).to(DEVICE)

    model = DrawCNN(num_classes=num_classes).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_acc, best_epoch, best_state = 0.0, 0, None
    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss_fn(model(images), labels).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_acc = (model(X_val_t).argmax(dim=1) == y_val_t).float().mean().item()

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - start
    print(f"{name:10s} val_acc={best_acc:.2%}  best epoch {best_epoch:2d}  ({train_time:.1f} s)")
    return best_state


def main():
    """Train 1 category CNN (3 classes) and 3 object CNNs (5 classes each)."""

    print(f"Device: {DEVICE}")
    class_names = get_class_names()
    X_train, y_train = load_data(TRAIN_DIR, class_names)
    X_val, y_val = load_data(VAL_DIR, class_names)

    # Which category does each of the 15 classes belong to?
    category_names = list(CATEGORIES)
    category_of = np.array([
        next(i for i, members in enumerate(CATEGORIES.values()) if name in members)
        for name in class_names
    ])

    # Step 1: category CNN (vehicle / household / animal)
    states = {"category": train_model(
        X_train, category_of[y_train], X_val, category_of[y_val],
        num_classes=len(category_names), name="category",
    )}

    # Step 2: one object CNN per category, trained only on its 5 classes
    for category, members in CATEGORIES.items():
        ids = [class_names.index(name) for name in members]
        train_mask = np.isin(y_train, ids)
        val_mask = np.isin(y_val, ids)

        # Relabel the 5 classes as 0..4
        relabel = {class_id: i for i, class_id in enumerate(ids)}
        states[category] = train_model(
            X_train[train_mask], np.array([relabel[c] for c in y_train[train_mask]]),
            X_val[val_mask], np.array([relabel[c] for c in y_val[val_mask]]),
            num_classes=len(members), name=category,
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"states": states, "categories": CATEGORIES, "class_names": class_names},
        HIERARCHICAL_PATH,
    )
    print(f"Models saved to {HIERARCHICAL_PATH}")


if __name__ == "__main__":
    main()