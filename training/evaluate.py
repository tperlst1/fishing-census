
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best.pt"

DATA_PATH = (
    ROOT / "datasets" / "aquarium" / "data.yaml"
)


def evaluate_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found."
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset configuration not found."
        )

    model = YOLO(str(MODEL_PATH))

    metrics = model.val(
        data="datasets/aquarium/data.yaml",
        imgsz=320,
        batch=1,
        workers=0,
        device=0,
        plots=False,
        save_json=False,
        verbose=False
    )

    print("Fishing Census Model Evaluation")

    print(
        f"mAP50: {metrics.box.map50:.4f}"
    )

    print(
        f"mAP50-95: {metrics.box.map:.4f}"
    )

    return metrics


if __name__ == "__main__":
    evaluate_model()
