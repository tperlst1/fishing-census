
import os
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / os.getenv(
    "YOLO_MODEL_PATH",
    "models/best.pt"
)


def capture(image_path):
    """Load a fishing-haul image."""

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Unable to load image: {image_path}"
        )

    return image


def create_detection_model(
    dataset=None,
    model_path=MODEL_PATH
):
    """Load trained YOLO weights."""

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Run python training/train.py first."
        )

    return YOLO(str(model_path))


def detect_objects(image, detection_model):
    """Perform YOLO object detection."""

    results = detection_model.predict(
        source=image,
        conf=float(os.getenv("DETECTION_CONFIDENCE", "0.10")),
        imgsz=640,
        verbose=False
    )

    return results[0]
