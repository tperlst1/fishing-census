
from backend.classifier import (
    classify_species,
    label_function
)


CLASSIFIER = {
    "fish": {
        "group": "target",
        "display_name": "Fish",
        "color": [0, 200, 0]
    },
    "shark": {
        "group": "non-target",
        "display_name": "Shark",
        "color": [0, 0, 255]
    }
}


def test_target_classification():

    result = label_function(
        "fish", 0.99, CLASSIFIER
    )

    assert result["group"] == "target"


def test_non_target_classification():

    result = label_function(
        "shark", 0.99, CLASSIFIER
    )

    assert result["group"] == "non-target"


def test_low_confidence_uncertain():

    result = label_function(
        "fish", 0.90, CLASSIFIER
    )

    assert result["group"] == "uncertain"


def test_threshold_boundary():

    result = label_function(
        "fish", 0.95, CLASSIFIER
    )

    assert result["group"] == "target"


def test_unknown_species_uncertain():

    result = label_function(
        "crab", 0.99, CLASSIFIER
    )

    assert result["group"] == "uncertain"


def test_species_name_normalization():

    result = classify_species(
        " FISH ",
        CLASSIFIER
    )

    assert result["group"] == "target"


def test_uncertain_color():

    result = label_function(
        "fish", 0.50, CLASSIFIER
    )

    assert result["color"] == [128, 128, 128]
