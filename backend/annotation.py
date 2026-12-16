
import os
import cv2

from collections import Counter

from backend.detector import detect_objects
from backend.classifier import label_function


def annotate(
    image,
    detection_model,
    classification_model,
    confidence_threshold=None
):
    """Detect, classify, annotate, and count organisms."""

    if confidence_threshold is None:
        confidence_threshold = float(
            os.getenv("CLASSIFICATION_CONFIDENCE", "0.75")
        )

    result = detect_objects(image, detection_model)

    annotated_image = image.copy()

    detections = []

    counts = {
        "species": Counter(),
        "group": Counter()
    }

    if result.boxes is None:
        return annotated_image, detections, counts

    for box in result.boxes:

        coordinates = (
            box.xyxy[0].cpu().numpy().astype(int)
        )

        x1, y1, x2, y2 = coordinates

        confidence = float(box.conf[0].cpu().item())

        class_id = int(box.cls[0].cpu().item())

        species = str(result.names[class_id]).lower()

        label = label_function(
            species,
            confidence,
            classification_model,
            confidence_threshold
        )

        class_name = label["class_name"]
        group = label["group"]
        color = tuple(label["color"])

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        text = (
            f"{class_name} | {group} | {confidence:.1%}"
        )

        cv2.putText(
            annotated_image,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

        detection = {
            "species": class_name,
            "predicted_class": species,
            "group": group,
            "confidence": confidence,
            "box": coordinates.tolist()
        }

        detections.append(detection)

        counts["species"][class_name] += 1
        counts["group"][group] += 1

    return annotated_image, detections, counts
