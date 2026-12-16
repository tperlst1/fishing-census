
import os
import shutil
from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"

DATASET_DIR = ROOT / "datasets" / "aquarium"


def download_dataset():
    """Download Aquarium Combined dataset version 6."""

    api_key = os.getenv("ROBOFLOW_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "ROBOFLOW_API_KEY is missing."
        )

    rf = Roboflow(api_key=api_key)

    project = (
        rf.workspace("brad-dwyer")
        .project("aquarium-combined")
    )

    dataset = project.version(6).download(
        "yolov8",
        location=str(DATASET_DIR)
    )

    return Path(dataset.location)


def create_detection_model(dataset=None):
    """Train YOLO11 on the downloaded dataset."""

    if dataset is None:
        dataset = download_dataset()

    yaml_path = Path(dataset) / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Dataset configuration missing: {yaml_path}"
        )

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(yaml_path),
        epochs=50,
        imgsz=416,
        batch=1,
        workers=0,
        seed=42,
        device=0,
        cache=False,
        amp=False,
        val=False,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=2,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=10,
        project=str(ROOT / "runs"),
        name="fishing_census_detection"
    )

    best_weights = (
        Path(model.trainer.save_dir)
        / "weights"
        / "best.pt"
    )

    if not best_weights.exists():
        raise FileNotFoundError(
            "Training did not produce best.pt."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    destination = MODEL_DIR / "best.pt"

    shutil.copy2(
        best_weights,
        destination
    )

    print(f"Model saved: {destination}")

    return destination


if __name__ == "__main__":
    create_detection_model()
