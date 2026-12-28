import os
import random

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from model.siamese_model import SiameseNetwork


# ==============================
# 1. Project configuration
# ==============================

DATASET_PATH = "dataset/raw"

IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)
# ==============================
# 2. Image preprocessing
# ==============================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])
# ==============================
# 3. Find all object images
# ==============================

def get_images():
    images = []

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

            for filename in os.listdir(object_path):

                if filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    image_path = os.path.join(
                        object_path,
                        filename
                    )

                    images.append({
                        "path": image_path,
                        "category": category,
                        "object": object_name
                    })

    return images


# Test image discovery

images = get_images()

print("Number of images found:", len(images))
# ==============================
# 4. Create image pairs
# ==============================

def create_pairs(images):
    pairs = []

    # Group images by physical object
    objects = {}

    for image in images:
        object_name = image["object"]

        if object_name not in objects:
            objects[object_name] = []

        objects[object_name].append(image)

    object_names = list(objects.keys())

    # Create positive pairs (same object)
    for object_name in object_names:

        object_images = objects[object_name]

        for i in range(len(object_images)):
            for j in range(i + 1, len(object_images)):

                pairs.append((
                    object_images[i]["path"],
                    object_images[j]["path"],
                    1
                ))

    # Create negative pairs (different objects)
    for i in range(len(object_names)):

        for j in range(i + 1, len(object_names)):

            object1 = objects[object_names[i]]
            object2 = objects[object_names[j]]

            for image1 in object1:
                for image2 in object2:

                    pairs.append((
                        image1["path"],
                        image2["path"],
                        0
                    ))

    random.shuffle(pairs)

    return pairs
# Test pair creation

pairs = create_pairs(images)

print("Number of pairs:", len(pairs))
# ==============================
# 5. PyTorch Dataset
# ==============================

class SiameseDataset(Dataset):

    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):

        image1_path, image2_path, label = self.pairs[index]

        image1 = Image.open(image1_path).convert("RGB")
        image2 = Image.open(image2_path).convert("RGB")

        if self.transform:
            image1 = self.transform(image1)
            image2 = self.transform(image2)

        label = torch.tensor(
            label,
            dtype=torch.float32
        )

        return image1, image2, label
    # Create PyTorch dataset

dataset = SiameseDataset(
    pairs,
    transform=transform
)

print("Dataset size:", len(dataset))
# ==============================
# 5.5 Split dataset
# ==============================

from torch.utils.data import random_split

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size]
)

print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))
# ==============================
# 5.6 Create DataLoaders
# ==============================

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

print("Training batches:", len(train_loader))
print("Testing batches:", len(test_loader))
# ==============================
# 5.7 Load Siamese Model
# ==============================

model = SiameseNetwork().to(DEVICE)

print("Siamese model loaded successfully!")
# ==============================
# 5.8 Loss Function and Optimizer
# ==============================

criterion = torch.nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("Loss function and optimizer created successfully!")
# ==============================
# 5.9 Training Loop
# ==============================

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for image1, image2, label in train_loader:

        image1 = image1.to(DEVICE)
        image2 = image2.to(DEVICE)
        label = label.to(DEVICE)

        # Get embeddings
        embedding1, embedding2 = model(
            image1,
            image2
        )

        # Calculate distance
        distance = torch.nn.functional.pairwise_distance(
            embedding1,
            embedding2
        )

        # Convert distance to similarity
        similarity = torch.exp(-distance)

        # Calculate loss
        loss = criterion(
            similarity,
            label
        )

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {average_loss:.4f}"
    )

print("Training completed!")
# ==============================
# 5.10 Save trained model
# ==============================

MODEL_PATH = "model/findit_siamese.pth"

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("Trained model saved successfully!")
print("Saved to:", MODEL_PATH)
# ==============================
# 5.11 Evaluate Model
# ==============================

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for image1, image2, label in test_loader:

        image1 = image1.to(DEVICE)
        image2 = image2.to(DEVICE)
        label = label.to(DEVICE)

        # Get embeddings
        embedding1, embedding2 = model(
            image1,
            image2
        )

        # Calculate distance
        distance = torch.nn.functional.pairwise_distance(
            embedding1,
            embedding2
        )

        # Convert distance to similarity
        similarity = torch.exp(-distance)

        # Predict match / no match
        prediction = (similarity >= 0.5).float()

        correct += (
            prediction == label
        ).sum().item()

        total += label.size(0)

accuracy = (correct / total) * 100

print("Testing completed!")
print(f"Test Accuracy: {accuracy:.2f}%")