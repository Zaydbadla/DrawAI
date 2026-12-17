from torch import nn


class DrawCNN(nn.Module):
    """Small CNN for 28x28 sketches, as sketched on the whiteboard."""

    def __init__(self, num_classes=15, embedding_dim=512):
        super().__init__()

        # Backbone: finds strokes first, then shapes
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # 28x28x32
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 14x14x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 14x14x64
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 7x7x64
            nn.Flatten(),                                 # 3136
            nn.Linear(7 * 7 * 64, embedding_dim),         # 512 = embedding
            nn.ReLU(),
        )

        # Classifier head: decides the class
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embedding_dim, num_classes),
        )

    def embed(self, x):
        """Return the 512-dim embedding of the images."""
        return self.features(x)

    def forward(self, x):
        """Return one score per class."""
        return self.classifier(self.embed(x))