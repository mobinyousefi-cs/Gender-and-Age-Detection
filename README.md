# Gender and Age Detection with OpenCV

A clean, production-ready Python project for **gender and age detection** from face images using **OpenCV DNN** and pre-trained **CNN models** (by Tal Hassner & Gil Levi, trained on the Adience benchmark dataset).

The model predicts:

- **Gender:** `Male`, `Female`
- **Age Ranges:** `(0–2)`, `(4–6)`, `(8–12)`, `(15–20)`, `(25–32)`, `(38–43)`, `(48–53)`, `(60–100)`

This repository follows a modular, research-friendly, and professional Python package layout:

- `src/` → all main logic inside `gender_age_detection` package.
- `tests/` → Pytest-based unit & smoke tests.
- `pyproject.toml` → configuration for dependencies, formatting, linting, and CLI.
- `LICENSE` → MIT open-source license.

---

## 🧠 What is Computer Vision?

Computer Vision is the field that enables computers to see and interpret images and videos as humans do. It involves acquiring, processing, and analyzing visual data to extract meaningful information. Applications include object detection, video tracking, motion estimation, and image restoration.

## 🔍 What is OpenCV?

OpenCV (Open Source Computer Vision Library) is an open-source computer vision and machine learning library capable of processing real-time image and video data. It supports multiple deep learning frameworks such as **TensorFlow**, **Caffe**, and **PyTorch**.

## 🧩 What is a CNN?

A Convolutional Neural Network (CNN) is a deep learning model especially effective for image recognition and classification. It consists of multiple convolutional, pooling, and fully connected layers that automatically learn spatial hierarchies of features from data.

---

## 🎯 Project Objective

To build a gender and age detector that can approximately guess the gender and age range of a person (from their face) in a picture using Deep Learning models trained on the **Adience dataset**.

The predicted gender can be `Male` or `Female`, and the predicted age belongs to one of the eight predefined ranges.

---

## 🧱 CNN Architecture Overview

The CNN used for age and gender classification consists of:

- **Convolutional layer 1:** 96 nodes, kernel size 7
- **Convolutional layer 2:** 256 nodes, kernel size 5
- **Convolutional layer 3:** 384 nodes, kernel size 3
- **Two fully connected layers:** 512 nodes each
- **Final softmax layer:** 8 outputs (for age ranges)

---

## 📁 Dataset Information

We use the **Adience Benchmark Dataset** for gender and age classification:

📦 **Download:** [Kaggle: Adience Benchmark Gender and Age Classification](https://www.kaggle.com/ttungl/adience-benchmark-gender-and-age-classification)

- 26,580 face images of 2,284 subjects.
- Images collected under real-world conditions (lighting, pose, noise).
- Each image is labeled by gender and one of 8 age ranges.

---

## 🧰 Project Structure

```text
gender-age-detection/
├─ src/
│  └─ gender_age_detection/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ models.py
│     ├─ pipeline.py
│     └─ cli.py
├─ tests/
│  └─ test_imports.py
├─ README.md
├─ pyproject.toml
├─ .gitignore
└─ LICENSE
```

Add a folder for models:

```text
src/gender_age_detection/models/
├─ deploy.prototxt
├─ res10_300x300_ssd_iter_140000.caffemodel
├─ age_deploy.prototxt
├─ age_net.caffemodel
├─ gender_deploy.prototxt
└─ gender_net.caffemodel
```

---

## ⚙️ Installation

1. **Clone the Repository**

```bash
git clone https://github.com/mobinyousefi-cs/gender-age-detection.git
cd gender-age-detection
```

2. **Create and Activate a Virtual Environment**

```bash
python -m venv .venv
source .venv/bin/activate  # Linux / macOS
# or
.venv\Scripts\activate     # Windows
```

3. **Install the Dependencies**

```bash
pip install --upgrade pip
pip install -e .
```

This will install all dependencies and register the CLI tool `gender-age-detect`.

---

## 🧠 Required Model Files

This project uses the following pre-trained models:

| Model Type | Prototxt File | Caffe Model |
|-------------|----------------|--------------|
| Face Detector | `deploy.prototxt` | `res10_300x300_ssd_iter_140000.caffemodel` |
| Age Classifier | `age_deploy.prototxt` | `age_net.caffemodel` |
| Gender Classifier | `gender_deploy.prototxt` | `gender_net.caffemodel` |

📂 Place all these files under:

```
src/gender_age_detection/models/
```

These models are available via OpenCV model zoo and from Tal Hassner & Gil Levi’s Adience project.

---

## 🚀 Usage

### ▶️ 1. Command Line Interface (CLI)

#### Detect Gender & Age in an Image

```bash
gender-age-detect image path/to/image.jpg --output annotated.jpg --min-confidence 0.7
```

#### Detect in Real-Time Using Webcam

```bash
gender-age-detect webcam --device 0 --min-confidence 0.7
```

#### CLI Help

```bash
gender-age-detect --help
gender-age-detect image --help
gender-age-detect webcam --help
```

---

### ▶️ 2. Python API Usage

```python
from pathlib import Path
import cv2
from gender_age_detection import GenderAgeDetector

image_path = Path("path/to/image.jpg")
image = cv2.imread(str(image_path))

detector = GenderAgeDetector(confidence_threshold=0.7)
predictions = detector.predict(image)

for pred in predictions:
    print(f"Face #{pred.id}: {pred.gender_label}, {pred.age_label}")

annotated = GenderAgeDetector.draw_predictions(image, predictions)
cv2.imwrite("annotated.jpg", annotated)
```

---

## 🧩 Core Modules

### `GenderAgeDetector`
- Handles face detection, classification, and labeling.
- Encapsulates OpenCV DNN networks for clean modularity.

### `config.py`
- Centralized configuration for model paths, mean values, and labels.

### `models.py`
- Handles model loading and validation.

### `pipeline.py`
- Defines data classes for predictions and the core logic pipeline.

### `cli.py`
- Provides a powerful Typer-based CLI for image & webcam inference.

---

## 🧪 Testing

Run tests using **pytest**:

```bash
pytest
```

Tests validate imports, initialization, and rendering logic (no model files required).

---

## 🧭 Extensions & Future Work

You can extend this project by:

- Training your **own CNN models** for better accuracy.
- Adding **video file processing**.
- Integrating with **FastAPI / Flask** for REST APIs.
- Building a **Streamlit or Gradio** dashboard for live demos.
- Deploying to cloud services (AWS, GCP, Azure).

---

## 🧾 License

This project is licensed under the **MIT License**. See the [LICENSE](./LICENSE) file for details.

---

## 🧑‍💻 Author

**Mobin Yousefi**  
🎓 M.Sc. Computer Science  
💻 GitHub: [mobinyousefi-cs](https://github.com/mobinyousefi-cs)  
📅 Created: November 2025  
📜 License: MIT

---

## 🙌 Credits

- **Tal Hassner & Gil Levi** – Original CNN models trained on the Adience benchmark dataset.
- **OpenCV DNN Team** – For their SSD face detection model and OpenCV DNN framework.
- **Kaggle Community** – For hosting the Adience benchmark dataset.

---

> *If you use this project in academic or research work, please cite the original Adience dataset and pre-trained model authors.*

