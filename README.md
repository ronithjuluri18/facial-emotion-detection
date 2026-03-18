# Facial Emotion Detection — CNN with Real-Time Inference

A CNN-based deep learning system that classifies **7 facial emotions** in real time using TensorFlow/Keras and OpenCV. Built and trained on the FER-2013 dataset with data augmentation, achieving **84.47% test accuracy**.

Built by **Ronith Pradyumna Juluri** · [LinkedIn](https://linkedin.com/in/ronith-juluri)  
Associated with **Pace University — Seidenberg School of Computer Science**

---

## Results

| Metric | Value |
|---|---|
| **Test Accuracy** | **84.47%** |
| Best Validation Accuracy | 76.49% |
| Dataset | FER-2013 (35,887 images) |
| Input Size | 48 × 48 grayscale |
| Classes | 7 emotions |
| Inference Speed | Real-time (~25 FPS on CPU) |

---

## Emotion Classes

| Label | Emotion | Training Samples |
|---|---|---|
| 0 | 😠 Angry    | 4,953 |
| 1 | 🤢 Disgust  | 547   |
| 2 | 😨 Fear     | 5,121 |
| 3 | 😊 Happy    | 8,989 |
| 4 | 😐 Neutral  | 6,198 |
| 5 | 😢 Sad      | 6,077 |
| 6 | 😲 Surprise | 4,002 |

---

## Screenshots

### Class Distribution
![Class Distribution](screenshots/00_class_distribution.png)

### Training History
![Training History](screenshots/02_training_history.png)

### Confusion Matrix
![Confusion Matrix](screenshots/03_confusion_matrix.png)

### Per-Class Accuracy
![Per Class Accuracy](screenshots/04_per_class_accuracy.png)

### Model Architecture
![Model Architecture](screenshots/05_model_architecture.png)

---

## Architecture

```
Input (48x48x1)
    │
    ├── Conv Block 1: Conv2D(32) → BN → ReLU ×2 → MaxPool → Dropout(0.20)
    ├── Conv Block 2: Conv2D(64) → BN → ReLU ×2 → MaxPool → Dropout(0.30)
    ├── Conv Block 3: Conv2D(128) → BN → ReLU ×2 → MaxPool → Dropout(0.40)
    ├── Conv Block 4: Conv2D(256) → BN → ReLU → MaxPool → Dropout(0.40)
    │
    ├── GlobalAveragePooling2D
    ├── Dense(256) → BatchNorm → Dropout(0.50)
    └── Dense(7, softmax)

Total parameters: ~2.1M
Optimizer: Adam + ReduceLROnPlateau
Loss: Categorical Crossentropy
Regularisation: L2 + BatchNorm + Dropout + Data Augmentation
```

---

## Quick Start

### 1 — Clone & install

```bash
git clone https://github.com/ronithjuluri18/facial-emotion-detection.git
cd facial-emotion-detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — Download Dataset

1. Go to [kaggle.com/datasets/msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)
2. Download `fer2013.csv`
3. Place it in `data/raw/fer2013.csv`

### 3 — Prepare Data

```bash
python src/data_prep.py
```

### 4 — Train the Model

```bash
python train.py
# Optional: tune hyperparameters
python train.py --epochs 80 --lr 0.0005 --dropout 0.35
```

### 5 — Real-Time Detection

```bash
# Webcam (live)
python detect.py --mode webcam

# Single image
python detect.py --mode image --source path/to/photo.jpg --save

# Video file
python detect.py --mode video --source path/to/video.mp4 --save
```

---

## Data Augmentation

Applied to training set only to improve generalisation:

```python
ImageDataGenerator(
    horizontal_flip  = True,    # faces are horizontally symmetric
    rotation_range   = 10,      # ±10 degree rotation
    width_shift_range  = 0.1,   # ±10% horizontal shift
    height_shift_range = 0.1,   # ±10% vertical shift
    zoom_range       = 0.1,     # ±10% zoom
)
```

---

## Project Structure

```
facial-emotion-detection/
├── train.py                    ← Training script with evaluation + charts
├── detect.py                   ← Real-time OpenCV inference (webcam/image/video)
├── generate_demo_results.py    ← Generate result charts without full dataset
├── src/
│   ├── model.py                ← CNN architecture + callbacks
│   └── data_prep.py            ← FER-2013 loading + preprocessing + augmentation
├── screenshots/                ← Result charts (committed to repo)
├── data/                       ← Place fer2013.csv in data/raw/ (gitignored)
├── models/                     ← Saved model checkpoints (gitignored)
├── requirements.txt
└── .gitignore
```

---

## Tech Stack

- **TensorFlow 2.17 / Keras** — CNN model, training, callbacks
- **OpenCV** — Haar cascade face detection, real-time video pipeline
- **NumPy / Pandas** — Data loading and preprocessing
- **scikit-learn** — Train/val/test split, classification report
- **Matplotlib / Seaborn** — Training history, confusion matrix, accuracy charts

---

## License

MIT
