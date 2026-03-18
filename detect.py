"""
detect.py — Real-time facial emotion detection using OpenCV.

Modes:
    webcam  : live feed from your camera
    image   : single image file
    video   : pre-recorded video file

Usage:
    python detect.py --mode webcam
    python detect.py --mode image  --source path/to/image.jpg
    python detect.py --mode video  --source path/to/video.mp4
    python detect.py --mode image  --source path/to/image.jpg --save
"""

import cv2
import numpy as np
import argparse
import time
from pathlib import Path
import tensorflow as tf

# ── Constants ──────────────────────────────────────────────────────────────────
IMG_SIZE = 48

EMOTION_LABELS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

# Color per emotion (BGR)
EMOTION_COLORS = {
    "Angry":    (0,   0,   220),
    "Disgust":  (0,   140, 0),
    "Fear":     (128, 0,   128),
    "Happy":    (0,   215, 255),
    "Sad":      (200, 100, 0),
    "Surprise": (0,   165, 255),
    "Neutral":  (180, 180, 180),
}

# Haar cascade for face detection (built into OpenCV)
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ── Load model & cascade ───────────────────────────────────────────────────────

def load_model(model_path: str = "models/best_model.keras") -> tf.keras.Model:
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train.py first."
        )
    print(f"[Detect] Loading model from {model_path}…")
    return tf.keras.models.load_model(model_path)


def load_cascade() -> cv2.CascadeClassifier:
    cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if cascade.empty():
        raise RuntimeError("Failed to load Haar cascade for face detection.")
    return cascade


# ── Preprocessing ──────────────────────────────────────────────────────────────

def preprocess_face(face_roi: np.ndarray) -> np.ndarray:
    """Resize, normalise, and reshape a face crop for model input."""
    gray    = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    normed  = resized.astype(np.float32) / 255.0
    return normed.reshape(1, IMG_SIZE, IMG_SIZE, 1)


# ── Inference ─────────────────────────────────────────────────────────────────

def predict_emotion(model, face_input: np.ndarray) -> tuple[str, float, dict]:
    """
    Run inference on a preprocessed face.
    Returns (emotion_label, confidence, all_scores_dict).
    """
    probs      = model.predict(face_input, verbose=0)[0]
    idx        = int(np.argmax(probs))
    label      = EMOTION_LABELS[idx]
    confidence = float(probs[idx])
    all_scores = {EMOTION_LABELS[i]: float(probs[i]) for i in range(len(probs))}
    return label, confidence, all_scores


# ── Drawing ───────────────────────────────────────────────────────────────────

def draw_results(frame: np.ndarray, x: int, y: int, w: int, h: int,
                 label: str, confidence: float, all_scores: dict) -> np.ndarray:
    """Draw bounding box, label, confidence bar, and score bars onto frame."""
    color = EMOTION_COLORS.get(label, (255, 255, 255))

    # Bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Label + confidence
    text = f"{label}: {confidence:.0%}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 8, y), color, -1)
    cv2.putText(frame, text, (x + 4, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Mini score bars (top-right corner)
    bar_x, bar_y = 10, 10
    for i, (emo, score) in enumerate(sorted(all_scores.items(),
                                            key=lambda kv: kv[1], reverse=True)):
        bar_color = EMOTION_COLORS.get(emo, (200, 200, 200))
        bar_len   = int(score * 120)
        cy        = bar_y + i * 22
        cv2.rectangle(frame, (bar_x, cy), (bar_x + bar_len, cy + 15), bar_color, -1)
        cv2.putText(frame, f"{emo[:3]} {score:.0%}",
                    (bar_x + 125, cy + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return frame


# ── Per-frame processing ──────────────────────────────────────────────────────

def process_frame(frame: np.ndarray, model, cascade) -> tuple[np.ndarray, list]:
    """Detect faces, predict emotions, annotate frame."""
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                     minNeighbors=5, minSize=(30, 30))
    results = []
    for (x, y, w, h) in faces:
        face_roi              = frame[y:y+h, x:x+w]
        face_input            = preprocess_face(face_roi)
        label, conf, scores   = predict_emotion(model, face_input)
        frame                 = draw_results(frame, x, y, w, h, label, conf, scores)
        results.append({"bbox": (x, y, w, h), "emotion": label, "confidence": conf})

    # FPS counter
    return frame, results


# ── Modes ─────────────────────────────────────────────────────────────────────

def run_webcam(model, cascade):
    print("[Detect] Starting webcam… Press Q to quit.")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Detect] ERROR: Cannot open webcam.")
        return

    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, _ = process_frame(frame, model, cascade)

        # FPS
        fps        = 1.0 / (time.time() - prev_time)
        prev_time  = time.time()
        cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 100, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Facial Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_image(model, cascade, source: str, save: bool = False):
    frame = cv2.imread(source)
    if frame is None:
        print(f"[Detect] ERROR: Cannot read image from {source}")
        return

    frame, results = process_frame(frame, model, cascade)

    print(f"\n[Detect] Detected {len(results)} face(s):")
    for i, r in enumerate(results, 1):
        print(f"  Face {i}: {r['emotion']} ({r['confidence']:.1%})")

    if save:
        out = "screenshots/detected_" + Path(source).name
        cv2.imwrite(out, frame)
        print(f"[Detect] Saved → {out}")
    else:
        cv2.imshow("Facial Emotion Detection", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video(model, cascade, source: str, save: bool = False):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[Detect] ERROR: Cannot open video {source}")
        return

    writer = None
    if save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25
        w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out    = "screenshots/detected_" + Path(source).name
        writer = cv2.VideoWriter(out, fourcc, fps, (w, h))

    print(f"[Detect] Processing {source}… Press Q to stop.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame, _ = process_frame(frame, model, cascade)
        if writer:
            writer.write(frame)
        cv2.imshow("Facial Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
        print(f"[Detect] Saved → {out}")
    cv2.destroyAllWindows()


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",   choices=["webcam", "image", "video"], default="webcam")
    p.add_argument("--source", type=str, default=None, help="Path for image/video mode")
    p.add_argument("--model",  type=str, default="models/best_model.keras")
    p.add_argument("--save",   action="store_true", help="Save annotated output")
    return p.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    model   = load_model(args.model)
    cascade = load_cascade()

    if args.mode == "webcam":
        run_webcam(model, cascade)
    elif args.mode == "image":
        if not args.source:
            print("Provide --source path/to/image.jpg")
        else:
            run_image(model, cascade, args.source, save=args.save)
    elif args.mode == "video":
        if not args.source:
            print("Provide --source path/to/video.mp4")
        else:
            run_video(model, cascade, args.source, save=args.save)
