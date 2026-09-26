
import os
import sys
import sqlite3
import uuid
from datetime import datetime

import torch
import torch.nn.functional as F
from PIL import Image
from flask import (
    Flask, request, render_template,
    redirect, url_for, flash
)
from werkzeug.utils import secure_filename
from torchvision import transforms


# ==========================================================
# FINDIT AI - FLASK WEB APPLICATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "findit_improved.pth"
)

DATABASE_DIR = os.path.join(BASE_DIR, "database")
DATABASE_PATH = os.path.join(
    DATABASE_DIR, "findit.db"
)

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

os.makedirs(DATABASE_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "findit-ai-demo-key"

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
IMAGE_SIZE = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Provisional weights for the prototype.
IMAGE_WEIGHT = 0.60
LOCATION_WEIGHT = 0.25
DATE_WEIGHT = 0.15

# The image distance threshold is provisional.
DISTANCE_THRESHOLD = 0.5

sys.path.insert(0, BASE_DIR)

from model.siamese_model import SiameseNetwork


# ==========================================================
# DATABASE
# ==========================================================

def get_db():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_db()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_type TEXT NOT NULL,
            item_name TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT,
            location TEXT,
            item_date TEXT,
            image_path TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


init_db()


# ==========================================================
# LOAD TRAINED MODEL
# ==========================================================

model = SiameseNetwork()

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

print("FindIt AI model loaded.")
print("Running on:", DEVICE)


# ==========================================================
# IMAGE PREPROCESSING
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


def get_embedding(image_path):
    """Generate an embedding for an uploaded image."""

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        embedding = model.encoder(tensor)

    return embedding


def calculate_distance(path1, path2):
    """Calculate Euclidean distance between two embeddings."""

    embedding1 = get_embedding(path1)
    embedding2 = get_embedding(path2)

    distance = F.pairwise_distance(
        embedding1, embedding2
    )

    return distance.item()


def image_similarity(distance):
    """Return a prototype similarity score, not a probability."""

    return (1 / (1 + distance)) * 100


# ==========================================================
# CONTEXTUAL MATCHING
# ==========================================================

def location_similarity(location1, location2):
    """
    Basic exact-location comparison.
    This can later be replaced with geographic distance.
    """

    if not location1 or not location2:
        return 0

    if location1.strip().lower() == location2.strip().lower():
        return 100

    return 0


def date_similarity(date1, date2):
    """
    Compare reported dates.
    Items reported within 7 days receive a higher score.
    """

    if not date1 or not date2:
        return 0

    try:
        d1 = datetime.strptime(date1, "%Y-%m-%d").date()
        d2 = datetime.strptime(date2, "%Y-%m-%d").date()

        difference = abs((d1 - d2).days)

        if difference == 0:
            return 100
        elif difference <= 7:
            return 70
        elif difference <= 30:
            return 30
        else:
            return 0

    except ValueError:
        return 0


def calculate_final_score(
    image_score,
    location_score,
    date_score
):
    return (
        IMAGE_WEIGHT * image_score
        + LOCATION_WEIGHT * location_score
        + DATE_WEIGHT * date_score
    )


# ==========================================================
# FILE UPLOAD HELPERS
# ==========================================================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def save_uploaded_image(file):
    if not file or file.filename == "":
        return None

    if not allowed_file(file.filename):
        raise ValueError(
            "Use JPG, JPEG, PNG, or WEBP images."
        )

    original_name = secure_filename(file.filename)

    extension = original_name.rsplit(".", 1)[1].lower()

    unique_name = f"{uuid.uuid4().hex}.{extension}"

    absolute_path = os.path.join(
        UPLOAD_DIR, unique_name
    )

    file.save(absolute_path)

    # Store a relative path in the database.
    return os.path.relpath(
        absolute_path, BASE_DIR
    )


# ==========================================================
# HOME PAGE
# ==========================================================

@app.route("/")
def index():
    connection = get_db()

    lost_count = connection.execute(
        "SELECT COUNT(*) FROM items WHERE item_type='lost'"
    ).fetchone()[0]

    found_count = connection.execute(
        "SELECT COUNT(*) FROM items WHERE item_type='found'"
    ).fetchone()[0]

    recent_items = connection.execute("""
        SELECT * FROM items
        ORDER BY id DESC
        LIMIT 6
    """).fetchall()

    connection.close()

    return render_template(
        "index.html",
        lost_count=lost_count,
        found_count=found_count,
        recent_items=recent_items,
        results=None
    )


# ==========================================================
# REPORT LOST OR FOUND ITEM
# ==========================================================

@app.route("/report", methods=["POST"])
def report_item():

    item_type = request.form.get("item_type", "").lower()
    item_name = request.form.get("item_name", "").strip()
    category = request.form.get("category", "").strip()
    description = request.form.get("description", "").strip()
    location = request.form.get("location", "").strip()
    item_date = request.form.get("item_date", "").strip()

    image = request.files.get("image")

    if item_type not in ["lost", "found"]:
        flash("Select Lost or Found.")
        return redirect(url_for("index"))

    if not item_name or not category:
        flash("Enter the item name and category.")
        return redirect(url_for("index"))

    if not image or image.filename == "":
        flash("Please upload an item image.")
        return redirect(url_for("index"))

    try:
        image_path = save_uploaded_image(image)

    except ValueError as error:
        flash(str(error))
        return redirect(url_for("index"))

    connection = get_db()

    connection.execute("""
        INSERT INTO items (
            item_type, item_name, category,
            description, location, item_date,
            image_path, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        item_type,
        item_name,
        category,
        description,
        location,
        item_date,
        image_path,
        datetime.now().isoformat(timespec="seconds")
    ))

    connection.commit()
    connection.close()

    flash("Item reported successfully!")

    return redirect(url_for("index"))


# ==========================================================
# SEARCH POSSIBLE MATCHES
# ==========================================================

@app.route("/search", methods=["POST"])
def search_matches():

    lost_image = request.files.get("image")

    location = request.form.get("location", "").strip()
    item_date = request.form.get("item_date", "").strip()

    if not lost_image or lost_image.filename == "":
        flash("Upload the lost item's image to search.")
        return redirect(url_for("index"))

    try:
        lost_path = save_uploaded_image(lost_image)

    except ValueError as error:
        flash(str(error))
        return redirect(url_for("index"))

    absolute_lost_path = os.path.join(
        BASE_DIR, lost_path
    )

    connection = get_db()

    found_items = connection.execute("""
        SELECT * FROM items
        WHERE item_type = 'found'
    """).fetchall()

    connection.close()

    results = []

    for item in found_items:

        found_path = os.path.join(
            BASE_DIR, item["image_path"]
        )

        if not os.path.isfile(found_path):
            continue

        try:
            distance = calculate_distance(
                absolute_lost_path,
                found_path
            )

        except Exception as error:
            print(
                f"Skipping item {item['id']}: {error}"
            )
            continue

        visual_score = image_similarity(distance)

        loc_score = location_similarity(
            location, item["location"]
        )

        date_score = date_similarity(
            item_date, item["item_date"]
        )

        final_score = calculate_final_score(
            visual_score,
            loc_score,
            date_score
        )

        if distance < DISTANCE_THRESHOLD:
            visual_label = "Visually similar"
        else:
            visual_label = "Low visual similarity"

        results.append({
            "id": item["id"],
            "item_name": item["item_name"],
            "category": item["category"],
            "description": item["description"],
            "location": item["location"],
            "item_date": item["item_date"],
            "image_path": item["image_path"].replace(
                "\\", "/"
            ),
            "distance": round(distance, 4),
            "image_score": round(visual_score, 2),
            "location_score": loc_score,
            "date_score": date_score,
            "final_score": round(final_score, 2),
            "visual_label": visual_label
        })

    # Sort from highest contextual score to lowest.
    results.sort(
        key=lambda x: x["final_score"],
        reverse=True
    )

    # Show up to 5 candidates.
    results = results[:5]

    return render_template(
        "index.html",
        lost_count=0,
        found_count=len(found_items),
        recent_items=[],
        results=results
    )


# ==========================================================
# SERVE UPLOADED IMAGES
# ==========================================================

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(UPLOAD_DIR, filename)


# ==========================================================
# RUN APPLICATION
# ==========================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False
    )