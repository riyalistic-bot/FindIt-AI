import os
import sys
import sqlite3
import uuid
from datetime import datetime

import torch
import torch.nn.functional as F
from PIL import Image
from flask import (
    Flask,
    request,
    render_template,
    redirect,
    url_for,
    flash,
    send_from_directory
)
from torchvision import transforms
from werkzeug.utils import secure_filename


# ============================================================
# FINDIT AI - COMPLETE FLASK WEB APPLICATION
# ============================================================

print("=" * 60)
print("              FINDIT AI WEB APPLICATION")
print("=" * 60)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "findit_improved.pth"
)

DATABASE_DIR = os.path.join(
    BASE_DIR,
    "database"
)

DATABASE_PATH = os.path.join(
    DATABASE_DIR,
    "findit.db"
)

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "uploads"
)


# Create required folders automatically

os.makedirs(DATABASE_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ============================================================
# 2. FLASK APPLICATION
# ============================================================

app = Flask(__name__)

app.secret_key = os.environ.get("SECRET_KEY", "change-this-for-local-development")

# Maximum upload size = 8 MB
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024


# ============================================================
# 3. CONFIGURATION
# ============================================================

IMAGE_SIZE = 128

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp"
}

# Prototype weighting
IMAGE_WEIGHT = 0.60
LOCATION_WEIGHT = 0.25
DATE_WEIGHT = 0.15

# Current prototype threshold
DISTANCE_THRESHOLD = 0.5


# ============================================================
# 4. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", DEVICE)


# ============================================================
# 5. IMPORT SIAMESE MODEL
# ============================================================

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model.siamese_model import SiameseNetwork


# ============================================================
# 6. DATABASE
# ============================================================

def get_db():

    connection = sqlite3.connect(
        DATABASE_PATH
    )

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


# Initialize database
init_db()

print("Database initialized.")


# ============================================================
# 7. LOAD TRAINED AI MODEL
# ============================================================

print("\nLoading FindIt AI model...")

if not os.path.isfile(MODEL_PATH):

    raise FileNotFoundError(
        "\nERROR: Trained model not found!\n"
        f"Expected location:\n{MODEL_PATH}"
    )


model = SiameseNetwork()

import os
import sys
import sqlite3
import uuid
from datetime import datetime

import torch
import torch.nn.functional as F
from PIL import Image
from flask import (
    Flask,
    request,
    render_template,
    redirect,
    url_for,
    flash,
    send_from_directory
)
from torchvision import transforms
from werkzeug.utils import secure_filename


# ============================================================
# FINDIT AI - COMPLETE FLASK WEB APPLICATION
# ============================================================

print("=" * 60)
print("              FINDIT AI WEB APPLICATION")
print("=" * 60)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "findit_improved.pth"
)

DATABASE_DIR = os.path.join(
    BASE_DIR,
    "database"
)

DATABASE_PATH = os.path.join(
    DATABASE_DIR,
    "findit.db"
)

UPLOAD_DIR = os.path.join(
    BASE_DIR,
    "uploads"
)


# Create required folders automatically

os.makedirs(DATABASE_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ============================================================
# 2. FLASK APPLICATION
# ============================================================

app = Flask(__name__)

app.secret_key = os.environ.get("SECRET_KEY", "change-this-for-local-development")

# Maximum upload size = 8 MB
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024


# ============================================================
# 3. CONFIGURATION
# ============================================================

IMAGE_SIZE = 128

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp"
}

# Prototype weighting
IMAGE_WEIGHT = 0.60
LOCATION_WEIGHT = 0.25
DATE_WEIGHT = 0.15

# Current prototype threshold
DISTANCE_THRESHOLD = 0.5


# ============================================================
# 4. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", DEVICE)


# ============================================================
# 5. IMPORT SIAMESE MODEL
# ============================================================

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model.siamese_model import SiameseNetwork


# ============================================================
# 6. DATABASE
# ============================================================

def get_db():

    connection = sqlite3.connect(
        DATABASE_PATH
    )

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


# Initialize database
init_db()

print("Database initialized.")


# ============================================================
# 7. LOAD TRAINED AI MODEL
# ============================================================

print("\nLoading FindIt AI model...")

if not os.path.isfile(MODEL_PATH):

    raise FileNotFoundError(
        "\nERROR: Trained model not found!\n"
        f"Expected location:\n{MODEL_PATH}"
    )


model = SiameseNetwork()


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)


model.load_state_dict(
    checkpoint
)


model.to(DEVICE)

model.eval()


print("FindIt AI model loaded successfully!")


# ============================================================
# 8. IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor()

])


# ============================================================
# 9. IMAGE EMBEDDING
# ============================================================

def get_embedding(image_path):

    """
    Converts an image into a feature embedding
    using the trained Siamese CNN encoder.
    """

    image = Image.open(
        image_path
    ).convert("RGB")


    image_tensor = transform(
        image
    ).unsqueeze(0)


    image_tensor = image_tensor.to(
        DEVICE
    )


    with torch.no_grad():

        embedding = model.encoder(
            image_tensor
        )


    return embedding


# ============================================================
# 10. IMAGE DISTANCE
# ============================================================

def calculate_distance(
    image1_path,
    image2_path
):

    embedding1 = get_embedding(
        image1_path
    )

    embedding2 = get_embedding(
        image2_path
    )


    distance = F.pairwise_distance(
        embedding1,
        embedding2
    )


    return distance.item()


# ============================================================
# 11. IMAGE SIMILARITY SCORE
# ============================================================

def image_similarity(distance):

    """
    Converts distance into a simple prototype
    similarity score.

    This is NOT a probability of ownership.
    """

    similarity = (
        1 / (1 + distance)
    )

    return similarity * 100


# ============================================================
# 12. LOCATION SCORE
# ============================================================

def location_similarity(
    location1,
    location2
):

    if not location1 or not location2:
        return 0


    location1 = location1.strip().lower()
    location2 = location2.strip().lower()


    if location1 == location2:
        return 100


    return 0


# ============================================================
# 13. DATE SCORE
# ============================================================

def date_similarity(
    date1,
    date2
):

    if not date1 or not date2:
        return 0


    try:

        d1 = datetime.strptime(
            date1,
            "%Y-%m-%d"
        ).date()


        d2 = datetime.strptime(
            date2,
            "%Y-%m-%d"
        ).date()


        difference = abs(
            (d1 - d2).days
        )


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


# ============================================================
# 14. FINAL MATCH SCORE
# ============================================================

def calculate_final_score(
    image_score,
    location_score,
    date_score
):

    final_score = (

        IMAGE_WEIGHT * image_score

        + LOCATION_WEIGHT * location_score

        + DATE_WEIGHT * date_score

    )


    return final_score


# ============================================================
# 15. CHECK FILE TYPE
# ============================================================

def allowed_file(filename):

    return (

        "." in filename

        and

        filename.rsplit(
            ".",
            1
        )[1].lower()

        in ALLOWED_EXTENSIONS

    )


# ============================================================
# 16. SAVE UPLOADED IMAGE
# ============================================================

def save_uploaded_image(file):

    if not file:

        return None


    if file.filename == "":

        return None


    if not allowed_file(
        file.filename
    ):

        raise ValueError(
            "Invalid image format. "
            "Use JPG, JPEG, PNG or WEBP."
        )


    original_name = secure_filename(
        file.filename
    )


    extension = (
        original_name
        .rsplit(".", 1)[1]
        .lower()
    )


    unique_name = (
        f"{uuid.uuid4().hex}.{extension}"
    )


    absolute_path = os.path.join(
        UPLOAD_DIR,
        unique_name
    )


    file.save(
        absolute_path
    )


    # Store path relative to project
    relative_path = os.path.relpath(
        absolute_path,
        BASE_DIR
    )


    return relative_path


# ============================================================
# 17. HOME PAGE
# ============================================================

@app.route("/")
def index():

    connection = get_db()


    lost_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM items
        WHERE item_type = 'lost'
        """
    ).fetchone()[0]


    found_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM items
        WHERE item_type = 'found'
        """
    ).fetchone()[0]


    recent_items = connection.execute(
        """
        SELECT *
        FROM items
        ORDER BY id DESC
        LIMIT 6
        """
    ).fetchall()


    connection.close()


    return render_template(

        "index.html",

        lost_count=lost_count,

        found_count=found_count,

        recent_items=recent_items,

        results=None

    )


# ============================================================
# 18. REPORT LOST / FOUND ITEM
# ============================================================

@app.route(
    "/report",
    methods=["POST"]
)
def report_item():

    item_type = request.form.get(
        "item_type",
        ""
    ).lower()


    item_name = request.form.get(
        "item_name",
        ""
    ).strip()


    category = request.form.get(
        "category",
        ""
    ).strip()


    description = request.form.get(
        "description",
        ""
    ).strip()


    location = request.form.get(
        "location",
        ""
    ).strip()


    item_date = request.form.get(
        "item_date",
        ""
    ).strip()


    image = request.files.get(
        "image"
    )


    # Validate report type

    if item_type not in [
        "lost",
        "found"
    ]:

        flash(
            "Please select Lost or Found."
        )

        return redirect(
            url_for("index")
        )


    # Validate item information

    if not item_name:

        flash(
            "Please enter the item name."
        )

        return redirect(
            url_for("index")
        )


    if not category:

        flash(
            "Please select an item category."
        )

        return redirect(
            url_for("index")
        )


    if not image or image.filename == "":

        flash(
            "Please upload an item image."
        )

        return redirect(
            url_for("index")
        )


    # Save image

    try:

        image_path = save_uploaded_image(
            image
        )

    except ValueError as error:

        flash(
            str(error)
        )

        return redirect(
            url_for("index")
        )


    # Save report to database

    connection = get_db()


    connection.execute(
        """
        INSERT INTO items (

            item_type,
            item_name,
            category,
            description,
            location,
            item_date,
            image_path,
            created_at

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,

        (

            item_type,

            item_name,

            category,

            description,

            location,

            item_date,

            image_path,

            datetime.now().isoformat(
                timespec="seconds"
            )

        )

    )


    connection.commit()

    connection.close()


    flash(
        "Item reported successfully!"
    )


    return redirect(
        url_for("index")
    )


# ============================================================
# 19. SEARCH FOR POSSIBLE MATCHES
# ============================================================

@app.route(
    "/search",
    methods=["POST"]
)
def search_matches():

    lost_image = request.files.get(
        "image"
    )


    location = request.form.get(
        "location",
        ""
    ).strip()


    item_date = request.form.get(
        "item_date",
        ""
    ).strip()


    # Validate image

    if not lost_image or lost_image.filename == "":

        flash(
            "Please upload the lost item's image."
        )

        return redirect(
            url_for("index")
        )


    # Save temporary search image

    try:

        lost_path = save_uploaded_image(
            lost_image
        )

    except ValueError as error:

        flash(
            str(error)
        )

        return redirect(
            url_for("index")
        )


    absolute_lost_path = os.path.join(
        BASE_DIR,
        lost_path
    )


    # Get all found items

    connection = get_db()


    found_items = connection.execute(
        """
        SELECT *
        FROM items
        WHERE item_type = 'found'
        """
    ).fetchall()


    connection.close()


    results = []


    # ========================================================
    # COMPARE LOST IMAGE WITH EVERY FOUND ITEM
    # ========================================================

    for item in found_items:

        found_path = os.path.join(
            BASE_DIR,
            item["image_path"]
        )


        if not os.path.isfile(
            found_path
        ):

            continue


        try:

            # AI comparison

            distance = calculate_distance(

                absolute_lost_path,

                found_path

            )


            # Visual score

            visual_score = image_similarity(
                distance
            )


            # Context scores

            location_score = location_similarity(

                location,

                item["location"]

            )


            date_score = date_similarity(

                item_date,

                item["item_date"]

            )


            # Final ranking score

            final_score = calculate_final_score(

                visual_score,

                location_score,

                date_score

            )


            # Visual classification

            if distance < DISTANCE_THRESHOLD:

                visual_label = "Visually similar"

            else:

                visual_label = "Low visual similarity"


            # Store result

            results.append({

                "id":
                    item["id"],

                "item_name":
                    item["item_name"],

                "category":
                    item["category"],

                "description":
                    item["description"],

                "location":
                    item["location"],

                "item_date":
                    item["item_date"],

                "image_path":
                    item["image_path"].replace(
                        "\\",
                        "/"
                    ),

                "distance":
                    round(
                        distance,
                        4
                    ),

                "image_score":
                    round(
                        visual_score,
                        2
                    ),

                "location_score":
                    location_score,

                "date_score":
                    date_score,

                "final_score":
                    round(
                        final_score,
                        2
                    ),

                "visual_label":
                    visual_label

            })


        except Exception as error:

            print(
                f"Could not compare item "
                f"{item['id']}: {error}"
            )


    # ========================================================
    # SORT RESULTS
    # ========================================================

    results.sort(

        key=lambda item:
            item["final_score"],

        reverse=True

    )


    # Only show top 3

    results = results[:3]


    # ========================================================
    # RETURN RESULTS PAGE
    # ========================================================

    # Get current dashboard counts for the results page
    connection = get_db()

    lost_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM items
        WHERE item_type = 'lost'
        """
    ).fetchone()[0]

    found_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM items
        WHERE item_type = 'found'
        """
    ).fetchone()[0]

    recent_items = connection.execute(
        """
        SELECT *
        FROM items
        ORDER BY id DESC
        LIMIT 8
        """
    ).fetchall()

    connection.close()

    return render_template(

        "index.html",

        lost_count=lost_count,

        found_count=found_count,

        recent_items=recent_items,

        results=results

    )


# ============================================================
# 20. SERVE UPLOADED IMAGES
# ============================================================

@app.route(
    "/uploads/<path:filename>"
)
def uploaded_file(filename):

    return send_from_directory(

        UPLOAD_DIR,

        filename

    )


# ============================================================
# 21. ERROR HANDLING
# ============================================================

@app.errorhandler(
    413
)
def file_too_large(error):

    flash(
        "Image is too large. "
        "Maximum size is 8 MB."
    )

    return redirect(
        url_for("index")
    )


# ============================================================
# 22. START APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)

    print(
        "        FINDIT AI SERVER STARTING"
    )

    print("=" * 60)

    print(
        "\nOpen this address in your browser:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print(
        "\nPress CTRL+C to stop the server."
    )

    print("=" * 60 + "\n")


    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False,

        use_reloader=False

    )
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)


model.load_state_dict(
    checkpoint
)


model.to(DEVICE)

model.eval()


print("FindIt AI model loaded successfully!")


# ============================================================
# 8. IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor()

])


# ============================================================
# 9. IMAGE EMBEDDING
# ============================================================

def get_embedding(image_path):

    """
    Converts an image into a feature embedding
    using the trained Siamese CNN encoder.
    """

    image = Image.open(
        image_path
    ).convert("RGB")


    image_tensor = transform(
        image
    ).unsqueeze(0)


    image_tensor = image_tensor.to(
        DEVICE
    )


    with torch.no_grad():

        embedding = model.encoder(
            image_tensor
        )


    return embedding


# ============================================================
# 10. IMAGE DISTANCE
# ============================================================

def calculate_distance(
    image1_path,
    image2_path
):

    embedding1 = get_embedding(
        image1_path
    )

    embedding2 = get_embedding(
        image2_path
    )


    distance = F.pairwise_distance(
        embedding1,
        embedding2
    )


    return distance.item()


# ============================================================
# 11. IMAGE SIMILARITY SCORE
# ============================================================

def image_similarity(distance):

    """
    Converts distance into a simple prototype
    similarity score.

    This is NOT a probability of ownership.
    """

    similarity = (
        1 / (1 + distance)
    )

    return similarity * 100


# ============================================================
# 12. LOCATION SCORE
# ============================================================

def location_similarity(
    location1,
    location2
):

    if not location1 or not location2:
        return 0


    location1 = location1.strip().lower()
    location2 = location2.strip().lower()


    if location1 == location2:
        return 100


    return 0


# ============================================================
# 13. DATE SCORE
# ============================================================

def date_similarity(
    date1,
    date2
):

    if not date1 or not date2:
        return 0


    try:

        d1 = datetime.strptime(
            date1,
            "%Y-%m-%d"
        ).date()


        d2 = datetime.strptime(
            date2,
            "%Y-%m-%d"
        ).date()


        difference = abs(
            (d1 - d2).days
        )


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


# ============================================================
# 14. FINAL MATCH SCORE
# ============================================================

def calculate_final_score(
    image_score,
    location_score,
    date_score
):

    final_score = (

        IMAGE_WEIGHT * image_score

        + LOCATION_WEIGHT * location_score

        + DATE_WEIGHT * date_score

    )


    return final_score


# ============================================================
# 15. CHECK FILE TYPE
# ============================================================

def allowed_file(filename):

    return (

        "." in filename

        and

        filename.rsplit(
            ".",
            1
        )[1].lower()

        in ALLOWED_EXTENSIONS

    )


# ============================================================
# 16. SAVE UPLOADED IMAGE
# ============================================================

def save_uploaded_image(file):

    if not file:

        return None


    if file.filename == "":

        return None


    if not allowed_file(
        file.filename
    ):

        raise ValueError(
            "Invalid image format. "
            "Use JPG, JPEG, PNG or WEBP."
        )


    original_name = secure_filename(
        file.filename
    )


    extension = (
        original_name
        .rsplit(".", 1)[1]
        .lower()
    )


    unique_name = (
        f"{uuid.uuid4().hex}.{extension}"
    )


    absolute_path = os.path.join(
        UPLOAD_DIR,
        unique_name
    )


    file.save(
        absolute_path
    )


    # Store path relative to project
    relative_path = os.path.relpath(
        absolute_path,
        BASE_DIR
    )


    return relative_path


# ============================================================
# 17. HOME PAGE
# ============================================================

@app.route("/")
def index():

    connection = get_db()


    lost_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM items
        WHERE item_type = 'lost'
        """
    ).fetchone()[0]


    found_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM items
        WHERE item_type = 'found'
        """
    ).fetchone()[0]


    recent_items = connection.execute(
        """
        SELECT *
        FROM items
        ORDER BY id DESC
        LIMIT 6
        """
    ).fetchall()


    connection.close()


    return render_template(

        "index.html",

        lost_count=lost_count,

        found_count=found_count,

        recent_items=recent_items,

        results=None

    )


# ============================================================
# 18. REPORT LOST / FOUND ITEM
# ============================================================

@app.route(
    "/report",
    methods=["POST"]
)
def report_item():

    item_type = request.form.get(
        "item_type",
        ""
    ).lower()


    item_name = request.form.get(
        "item_name",
        ""
    ).strip()


    category = request.form.get(
        "category",
        ""
    ).strip()


    description = request.form.get(
        "description",
        ""
    ).strip()


    location = request.form.get(
        "location",
        ""
    ).strip()


    item_date = request.form.get(
        "item_date",
        ""
    ).strip()


    image = request.files.get(
        "image"
    )


    # Validate report type

    if item_type not in [
        "lost",
        "found"
    ]:

        flash(
            "Please select Lost or Found."
        )

        return redirect(
            url_for("index")
        )


    # Validate item information

    if not item_name:

        flash(
            "Please enter the item name."
        )

        return redirect(
            url_for("index")
        )


    if not category:

        flash(
            "Please select an item category."
        )

        return redirect(
            url_for("index")
        )


    if not image or image.filename == "":

        flash(
            "Please upload an item image."
        )

        return redirect(
            url_for("index")
        )


    # Save image

    try:

        image_path = save_uploaded_image(
            image
        )

    except ValueError as error:

        flash(
            str(error)
        )

        return redirect(
            url_for("index")
        )


    # Save report to database

    connection = get_db()


    connection.execute(
        """
        INSERT INTO items (

            item_type,
            item_name,
            category,
            description,
            location,
            item_date,
            image_path,
            created_at

        )

        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,

        (

            item_type,

            item_name,

            category,

            description,

            location,

            item_date,

            image_path,

            datetime.now().isoformat(
                timespec="seconds"
            )

        )

    )


    connection.commit()

    connection.close()


    flash(
        "Item reported successfully!"
    )


    return redirect(
        url_for("index")
    )


# ============================================================
# 19. SEARCH FOR POSSIBLE MATCHES
# ============================================================

@app.route(
    "/search",
    methods=["POST"]
)
def search_matches():

    lost_image = request.files.get(
        "image"
    )


    location = request.form.get(
        "location",
        ""
    ).strip()


    item_date = request.form.get(
        "item_date",
        ""
    ).strip()


    # Validate image

    if not lost_image or lost_image.filename == "":

        flash(
            "Please upload the lost item's image."
        )

        return redirect(
            url_for("index")
        )


    # Save temporary search image

    try:

        lost_path = save_uploaded_image(
            lost_image
        )

    except ValueError as error:

        flash(
            str(error)
        )

        return redirect(
            url_for("index")
        )


    absolute_lost_path = os.path.join(
        BASE_DIR,
        lost_path
    )


    # Get all found items

    connection = get_db()


    found_items = connection.execute(
        """
        SELECT *
        FROM items
        WHERE item_type = 'found'
        """
    ).fetchall()


    connection.close()


    results = []


    # ========================================================
    # COMPARE LOST IMAGE WITH EVERY FOUND ITEM
    # ========================================================

    for item in found_items:

        found_path = os.path.join(
            BASE_DIR,
            item["image_path"]
        )


        if not os.path.isfile(
            found_path
        ):

            continue


        try:

            # AI comparison

            distance = calculate_distance(

                absolute_lost_path,

                found_path

            )


            # Visual score

            visual_score = image_similarity(
                distance
            )


            # Context scores

            location_score = location_similarity(

                location,

                item["location"]

            )


            date_score = date_similarity(

                item_date,

                item["item_date"]

            )


            # Final ranking score

            final_score = calculate_final_score(

                visual_score,

                location_score,

                date_score

            )


            # Visual classification

            if distance < DISTANCE_THRESHOLD:

                visual_label = "Visually similar"

            else:

                visual_label = "Low visual similarity"


            # Store result

            results.append({

                "id":
                    item["id"],

                "item_name":
                    item["item_name"],

                "category":
                    item["category"],

                "description":
                    item["description"],

                "location":
                    item["location"],

                "item_date":
                    item["item_date"],

                "image_path":
                    item["image_path"].replace(
                        "\\",
                        "/"
                    ),

                "distance":
                    round(
                        distance,
                        4
                    ),

                "image_score":
                    round(
                        visual_score,
                        2
                    ),

                "location_score":
                    location_score,

                "date_score":
                    date_score,

                "final_score":
                    round(
                        final_score,
                        2
                    ),

                "visual_label":
                    visual_label

            })


        except Exception as error:

            print(
                f"Could not compare item "
                f"{item['id']}: {error}"
            )


    # ========================================================
    # SORT RESULTS
    # ========================================================

    results.sort(

        key=lambda item:
            item["final_score"],

        reverse=True

    )


    # Only show top 3

    results = results[:3]


    # ========================================================
    # RETURN RESULTS PAGE
    # ========================================================

    # Get current dashboard counts for the results page
    connection = get_db()

    lost_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM items
        WHERE item_type = 'lost'
        """
    ).fetchone()[0]

    found_count = connection.execute(
        """
        SELECT COUNT(*)
        FROM items
        WHERE item_type = 'found'
        """
    ).fetchone()[0]

    recent_items = connection.execute(
        """
        SELECT *
        FROM items
        ORDER BY id DESC
        LIMIT 8
        """
    ).fetchall()

    connection.close()

    return render_template(

        "index.html",

        lost_count=lost_count,

        found_count=found_count,

        recent_items=recent_items,

        results=results

    )


# ============================================================
# 20. SERVE UPLOADED IMAGES
# ============================================================

@app.route(
    "/uploads/<path:filename>"
)
def uploaded_file(filename):

    return send_from_directory(

        UPLOAD_DIR,

        filename

    )


# ============================================================
# 21. ERROR HANDLING
# ============================================================

@app.errorhandler(
    413
)
def file_too_large(error):

    flash(
        "Image is too large. "
        "Maximum size is 8 MB."
    )

    return redirect(
        url_for("index")
    )


# ============================================================
# 22. START APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)

    print(
        "        FINDIT AI SERVER STARTING"
    )

    print("=" * 60)

    print(
        "\nOpen this address in your browser:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print(
        "\nPress CTRL+C to stop the server."
    )

    print("=" * 60 + "\n")


    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False,

        use_reloader=False

    )