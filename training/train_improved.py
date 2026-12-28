import os
import sys
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATASET_PATH = "dataset/raw"

IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 50)
print("       FINDIT AI - IMPROVED TRAINING")
print("=" * 50)

print("Using device:", DEVICE)


# ============================================================
# 2. PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from model.siamese_model import SiameseNetwork


# ============================================================
# 3. FIND PHYSICAL OBJECTS
# ============================================================

def get_objects():

    objects = {}

    for category in os.listdir(DATASET_PATH):

        category_path = os.path.join(
            DATASET_PATH,
            category
        )

        if not os.path.isdir(category_path):
            continue

        for object_name in os.listdir(category_path):

            object_path = os.path.join(
                category_path,
                object_name
            )

            if not os.path.isdir(object_path):
                continue

            image_paths = []

            for filename in os.listdir(object_path):

                if filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):

                    image_paths.append(
                        os.path.join(
                            object_path,
                            filename
                        )
                    )

            if image_paths:

                objects[object_name] = {
                    "category": category,
                    "images": image_paths
                }

    return objects


objects = get_objects()

print("\nPhysical objects found:", len(objects))

for name, data in objects.items():

    print(
        f"  {name}: "
        f"{len(data['images'])} images"
    )


# ============================================================
# 4. SPLIT PHYSICAL OBJECTS
# ============================================================

object_names = list(objects.keys())

random.shuffle(object_names)

split_index = int(
    0.8 * len(object_names)
)

train_objects = object_names[:split_index]
test_objects = object_names[split_index:]

print("\nTraining objects:")

for name in train_objects:
    print(" ", name)

print("\nTesting objects:")

for name in test_objects:
    print(" ", name)


# ============================================================
# 5. CREATE IMAGE PAIRS
# ============================================================

def create_pairs(object_names):

    pairs = []

    # --------------------------
    # Positive pairs
    # Same physical object
    # --------------------------

    for object_name in object_names:

        image_paths = objects[
            object_name
        ]["images"]

        for i in range(
            len(image_paths)
        ):

            for j in range(
                i + 1,
                len(image_paths)
            ):

                pairs.append((
                    image_paths[i],
                    image_paths[j],
                    1
                ))

    # --------------------------
    # Negative pairs
    # Different objects
    # --------------------------

    for i in range(
        len(object_names)
    ):

        for j in range(
            i + 1,
            len(object_names)
        ):

            images1 = objects[
                object_names[i]
            ]["images"]

            images2 = objects[
                object_names[j]
            ]["images"]

            for image1 in images1:

                for image2 in images2:

                    pairs.append((
                        image1,
                        image2,
                        0
                    ))

    random.shuffle(pairs)

    return pairs


train_pairs = create_pairs(
    train_objects
)

test_pairs = create_pairs(
    test_objects
)

print("\nTraining pairs:", len(train_pairs))
print("Testing pairs:", len(test_pairs))


# ============================================================
# 6. IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(
        10
    ),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),

    transforms.ToTensor()
])


test_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor()
])


# ============================================================
# 7. DATASET CLASS
# ============================================================

class SiameseDataset(Dataset):

    def __init__(
        self,
        pairs,
        transform=None
    ):

        self.pairs = pairs
        self.transform = transform

    def __len__(self):

        return len(self.pairs)

    def __getitem__(
        self,
        index
    ):

        image1_path, image2_path, label = \
            self.pairs[index]

        image1 = Image.open(
            image1_path
        ).convert("RGB")

        image2 = Image.open(
            image2_path
        ).convert("RGB")

        if self.transform:

            image1 = self.transform(
                image1
            )

            image2 = self.transform(
                image2
            )

        label = torch.tensor(
            label,
            dtype=torch.float32
        )

        return (
            image1,
            image2,
            label
        )


train_dataset = SiameseDataset(
    train_pairs,
    train_transform
)

test_dataset = SiameseDataset(
    test_pairs,
    test_transform
)


# ============================================================
# 8. DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nTraining batches:",
      len(train_loader))

print("Testing batches:",
      len(test_loader))


# ============================================================
# 9. LOAD MODEL
# ============================================================

model = SiameseNetwork().to(
    DEVICE
)

print("\nSiamese model loaded!")


# ============================================================
# 10. CONTRASTIVE LOSS
# ============================================================

class ContrastiveLoss(
    nn.Module
):

    def __init__(
        self,
        margin=1.0
    ):

        super().__init__()

        self.margin = margin

    def forward(
        self,
        embedding1,
        embedding2,
        label
    ):

        distance = torch.nn.functional.pairwise_distance(
            embedding1,
            embedding2
        )

        positive_loss = (
            label *
            torch.pow(distance, 2)
        )

        negative_loss = (
            (1 - label) *
            torch.pow(
                torch.clamp(
                    self.margin - distance,
                    min=0.0
                ),
                2
            )
        )

        loss = (
            positive_loss +
            negative_loss
        ).mean()

        return loss


criterion = ContrastiveLoss(
    margin=1.0
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 11. TRAINING
# ============================================================

loss_history = []

print("\nStarting improved training...")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for image1, image2, label in train_loader:

        image1 = image1.to(
            DEVICE
        )

        image2 = image2.to(
            DEVICE
        )

        label = label.to(
            DEVICE
        )

        optimizer.zero_grad()

        embedding1, embedding2 = model(
            image1,
            image2
        )

        loss = criterion(
            embedding1,
            embedding2,
            label
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = (
        total_loss /
        len(train_loader)
    )

    loss_history.append(
        average_loss
    )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {average_loss:.4f}"
    )


print("\nTraining completed!")


# ============================================================
# 12. SAVE MODEL
# ============================================================

os.makedirs(
    "model",
    exist_ok=True
)

MODEL_PATH = (
    "model/findit_improved.pth"
)

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print(
    "Improved model saved to:",
    MODEL_PATH
)


# ============================================================
# 13. EVALUATION
# ============================================================

model.eval()

all_labels = []
all_predictions = []
all_distances = []

with torch.no_grad():

    for image1, image2, label in test_loader:

        image1 = image1.to(
            DEVICE
        )

        image2 = image2.to(
            DEVICE
        )

        embedding1, embedding2 = model(
            image1,
            image2
        )

        distance = torch.nn.functional.pairwise_distance(
            embedding1,
            embedding2
        )

        # Smaller distance = more similar
        prediction = (
            distance < 0.5
        ).float()

        all_labels.extend(
            label.numpy()
        )

        all_predictions.extend(
            prediction.cpu().numpy()
        )

        all_distances.extend(
            distance.cpu().numpy()
        )


# ============================================================
# 14. METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

cm = confusion_matrix(
    all_labels,
    all_predictions
)


print("\n" + "=" * 50)
print("          IMPROVED MODEL RESULTS")
print("=" * 50)

print(
    f"Accuracy : {accuracy * 100:.2f}%"
)

print(
    f"Precision: {precision * 100:.2f}%"
)

print(
    f"Recall   : {recall * 100:.2f}%"
)

print(
    f"F1 Score : {f1 * 100:.2f}%"
)

print("\nConfusion Matrix:")
print(cm)


# ============================================================
# 15. SAVE METRICS
# ============================================================

os.makedirs(
    "results/metrics",
    exist_ok=True
)

with open(
    "results/metrics/improved_results.txt",
    "w"
) as file:

    file.write(
        "FindIt AI Improved Model Results\n"
    )

    file.write(
        "================================\n\n"
    )

    file.write(
        f"Accuracy : {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Precision: {precision * 100:.2f}%\n"
    )

    file.write(
        f"Recall   : {recall * 100:.2f}%\n"
    )

    file.write(
        f"F1 Score : {f1 * 100:.2f}%\n\n"
    )

    file.write(
        "Confusion Matrix:\n"
    )

    file.write(
        str(cm)
    )


# ============================================================
# 16. LOSS GRAPH
# ============================================================

os.makedirs(
    "results/graphics",
    exist_ok=True
)

plt.figure()

plt.plot(
    range(
        1,
        EPOCHS + 1
    ),
    loss_history,
    marker="o"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Training Loss"
)

plt.title(
    "FindIt AI - Training Loss"
)

plt.grid()

plt.savefig(
    "results/graphics/training_loss.png"
)

plt.close()


# ============================================================
# 17. CONFUSION MATRIX GRAPH
# ============================================================

plt.figure()

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "FindIt AI - Confusion Matrix"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.colorbar()

for i in range(
    cm.shape[0]
):

    for j in range(
        cm.shape[1]
    ):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.savefig(
    "results/graphics/confusion_matrix.png"
)

plt.close()


print("\nResults saved successfully!")

print(
    "Loss graph:"
    " results/graphics/training_loss.png"
)

print(
    "Confusion matrix:"
    " results/graphics/confusion_matrix.png"
)

print(
    "Metrics:"
    " results/metrics/improved_results.txt"
)

print("\nFindIt AI improved pipeline finished!")