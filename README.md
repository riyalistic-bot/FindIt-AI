
# 🔍 FindIt AI
### AI-Powered Lost & Found System Using Computer Vision

FindIt AI is an intelligent campus lost-and-found platform that uses computer vision and deep learning to identify visually similar lost and found items.

Instead of relying entirely on manual descriptions and searching, users can upload an image of an item and receive potential matches based on visual similarity, location, and date information.

> **Project Status:** Prototype | Academic / Portfolio Project

---

## 🚀 Overview

Traditional lost-and-found systems often depend on manually written descriptions, making it difficult to identify items when descriptions are incomplete or inaccurate.

FindIt AI addresses this challenge through a Siamese Neural Network-based image similarity approach.

The application compares uploaded item images against existing listings and ranks potential matches using visual and contextual information.

## ✨ Key Features

- **Image-Based Matching:** Identifies visually similar lost and found items.
- **Siamese Neural Network:** Uses deep learning to compare image representations.
- **Contextual Ranking:** Incorporates location and date information to improve match relevance.
- **Web Interface:** Allows users to submit and explore item listings.
- **Database Integration:** Uses SQLite to manage application records.
- **Image Processing:** Supports image handling through Python imaging and computer vision libraries.

## 🧠 How It Works

1. A user uploads an image of a lost or found item.
2. The application processes the uploaded image.
3. The Siamese Neural Network extracts and compares visual representations.
4. Similarity scores are used to identify potential matches.
5. Location and date information contribute to match ranking.
6. The application presents relevant matching listings.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | OpenCV, Pillow |
| Backend | Flask |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |
| ML Utilities | NumPy, Scikit-learn |
| Visualization | Matplotlib |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
FindIt-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── model/
│   ├── siamese_model.py
│   ├── findit_improved.pth
│   └── findit_siamese.pth
│
├── training/
│   ├── train.py
│   └── train_improved.py
│
├── testing/
│   ├── evaluate.py
│   └── inference.py
│
├── templates/
│   └── index.html
│
└── static/
    ├── style.css
    └── script.js
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/riyalistic-bot/FindIt-AI.git
cd FindIt-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```powershell
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the environment

Set a secret key before launching the application.

**PowerShell:**
```powershell
$env:SECRET_KEY = "your-generated-secret-key"
```

### 5. Run the application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## 🎯 Learning Outcomes

Developing FindIt AI provided practical experience in:

- Building and working with Siamese Neural Networks.
- Training and integrating deep learning models.
- Image similarity and computer vision techniques.
- Developing backend applications using Flask.
- Database integration and application data management.
- Connecting machine learning models with a functional web interface.
- Managing project development using Git and GitHub.

## 🔮 Future Improvements

- Improve model accuracy and matching performance.
- Expand and diversify the image dataset.
- Introduce more advanced similarity evaluation techniques.
- Improve contextual ranking and search filters.
- Enhance the user experience and application interface.
- Explore deployment and scalability improvements.

---

## 👩‍💻 Author

**Riya Dafal**

Computer Science & Engineering Student

[GitHub](https://github.com/riyalistic-bot)

---

⭐ If you find this project interesting, feel free to explore the repository!
