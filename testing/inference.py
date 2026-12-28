
import os
import sys
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image


# ============================================================
# FINDIT AI - MULTIPLE IMAGE MATCHING SYSTEM
# ============================================================

print("=" * 60)
print("        FINDIT AI - IMAGE MATCHING SYSTEM")
print("=" * 60)


# ------------------------------------------------------------
# 1. PROJECT PATH
# ------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ------------------------------------------------------------
# 2. IMPORT MODEL
# ------------------------------------------------------------

from model.siamese_model import SiameseNetwork


# ------------------------------------------------------------
# 3. CONFIGURATION
# ------------------------------------------------------------

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "model",
    "findit_improved.pth"
)

IMAGE_SIZE = 128
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------------------------
# 4. IMAGE PREPROCESSING
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# ------------------------------------------------------------
# 5. LOAD TRAINED MODEL
# ------------------------------------------------------------

print("\nUsing device:", DEVICE)

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = SiameseNetwork()

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint)

model.to(DEVICE)
model.eval()

print("Trained model loaded successfully!")


# ------------------------------------------------------------
# 6. LOAD IMAGE
# ------------------------------------------------------------

def load_image(image_path):

    # Support relative paths from project root
    if not os.path.isabs(image_path):
        image_path = os.path.join(
            PROJECT_ROOT,
            image_path
        )

    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image_tensor = transform(image)

    return image_tensor.unsqueeze(0)


# ------------------------------------------------------------
# 7. GENERATE IMAGE EMBEDDING
# ------------------------------------------------------------

def get_embedding(image_path):

    image_tensor = load_image(image_path)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():
        embedding = model.encoder(image_tensor)

    return embedding


# ------------------------------------------------------------
# 8. CALCULATE DISTANCE
# ------------------------------------------------------------

def calculate_image_distance(
    image1_path,
    image2_path
):

    embedding1 = get_embedding(image1_path)
    embedding2 = get_embedding(image2_path)

    distance = F.pairwise_distance(
        embedding1,
        embedding2
    )

    return distance.item()


# ------------------------------------------------------------
# 9. SIMILARITY SCORE
# ------------------------------------------------------------

def distance_to_similarity(distance):

    similarity = 1 / (1 + distance)

    return similarity * 100


# ------------------------------------------------------------
# 10. CLASSIFY MATCH
# ------------------------------------------------------------

def classify_match(distance):

    if distance < THRESHOLD:
        return "MATCH"
    else:
        return "NO MATCH"


# ------------------------------------------------------------
# 11. COMPARE TWO IMAGES
# ------------------------------------------------------------

def compare_images(
    image1_path,
    image2_path,
    pair_name="Image Pair"
):

    print("\n" + "=" * 60)
    print(f"        {pair_name}")
    print("=" * 60)

    print("\nImage 1:", image1_path)
    print("Image 2:", image2_path)

    distance = calculate_image_distance(
        image1_path,
        image2_path
    )

    similarity = distance_to_similarity(distance)
    result = classify_match(distance)

    print("\n" + "-" * 60)
    print(f"Embedding Distance : {distance:.4f}")
    print(f"Similarity Score   : {similarity:.2f}%")
    print(f"Prediction         : {result}")
    print("-" * 60)

    return distance, similarity, result


# ------------------------------------------------------------
# 12. MAIN PROGRAM - COMPARE FOUR IMAGES
# ------------------------------------------------------------

if __name__ == "__main__":

    print("\nEnter four image paths.")
    print("Images 1 and 2 form Pair 1.")
    print("Images 3 and 4 form Pair 2.")

    image1 = input(
        "\nEnter Image 1 path: "
    ).strip().strip('"')

    image2 = input(
        "Enter Image 2 path: "
    ).strip().strip('"')

    image3 = input(
        "\nEnter Image 3 path: "
    ).strip().strip('"')

    image4 = input(
        "Enter Image 4 path: "
    ).strip().strip('"')

    try:

        # First comparison
        result1 = compare_images(
            image1,
            image2,
            "PAIR 1: IMAGE 1 vs IMAGE 2"
        )

        # Second comparison
        result2 = compare_images(
            image3,
            image4,
            "PAIR 2: IMAGE 3 vs IMAGE 4"
        )

        print("\n" + "=" * 60)
        print("              FINAL SUMMARY")
        print("=" * 60)

        print(
            f"Pair 1: {result1[2]} "
            f"({result1[1]:.2f}% similarity)"
        )

        print(
            f"Pair 2: {result2[2]} "
            f"({result2[1]:.2f}% similarity)"
        )

    except Exception as e:

        print("\nERROR:", e)

    print("\n" + "=" * 60)
    print("             INFERENCE COMPLETED")
    print("=" * 60)