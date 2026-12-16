
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "config" / "species.json"


def create_classification_model(config_path=CONFIG_PATH):
    """Load manual species classification configuration."""

    with open(config_path, "r", encoding="utf-8") as file:
        return json.load(file)


def classify_species(species, classification_model):
    """Determine the target grouping of a species."""

    species = str(species).lower().strip()

    return classification_model.get(
        species,
        {
            "group": "uncertain",
            "display_name": "Unrecognized species",
            "color": [128, 128, 128]
        }
    )


def label_function(
    species,
    confidence,
    classification_model,
    confidence_threshold=0.75
):
    """Assign class and grouping based on detection confidence."""

    if confidence < confidence_threshold:
        return {
            "class_name": "uncertain",
            "predicted_class": species,
            "group": "uncertain",
            "color": [128, 128, 128]
        }

    category = classify_species(
        species,
        classification_model
    )

    return {
        "class_name": species,
        "predicted_class": species,
        "group": category["group"],
        "color": category["color"]
    }
