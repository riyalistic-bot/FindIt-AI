import torch
import torch.nn as nn


class CNNEncoder(nn.Module):
    """
    CNN used to convert an object image into a feature embedding.
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.embedding(x)
        return x


class SiameseNetwork(nn.Module):
    """
    Siamese Neural Network for comparing two object images.
    """

    def __init__(self):
        super().__init__()

        # Both images use the SAME encoder.
        self.encoder = CNNEncoder()

    def forward(self, image1, image2):
        embedding1 = self.encoder(image1)
        embedding2 = self.encoder(image2)

        return embedding1, embedding2


def calculate_distance(embedding1, embedding2):
    """
    Calculates the distance between two image embeddings.
    Smaller distance = more similar images.
    """

    return torch.nn.functional.pairwise_distance(
        embedding1,
        embedding2
    )


if __name__ == "__main__":

    model = SiameseNetwork()

    # Test with two fake images.
    image1 = torch.randn(1, 3, 128, 128)
    image2 = torch.randn(1, 3, 128, 128)

    embedding1, embedding2 = model(image1, image2)

    distance = calculate_distance(
        embedding1,
        embedding2
    )

    print("Siamese model created successfully!")
    print("Embedding 1 shape:", embedding1.shape)
    print("Embedding 2 shape:", embedding2.shape)
    print("Distance:", distance.item())