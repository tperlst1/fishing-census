
from collections import Counter

from backend.quotas import (
    positive_quota_signal,
    negative_quota_signal,
    check_species_quotas,
    get_quota_status
)


def sample_counts():
    return {
        "species": Counter({
            "fish": 3,
            "shark": 1,
            "stingray": 1,
            "starfish": 1,
            "uncertain": 2
        }),
        "group": Counter({
            "target": 3,
            "non-target": 3,
            "uncertain": 2
        })
    }


def test_target_quota_reached():

    result = positive_quota_signal(
        sample_counts(), 3
    )

    assert result["reached"] is True
    assert result["count"] == 3


def test_target_quota_not_reached():

    result = positive_quota_signal(
        sample_counts(), 5
    )

    assert result["reached"] is False


def test_non_target_warning():

    result = negative_quota_signal(
        sample_counts(), 3
    )

    assert result["reached"] is True


def test_zero_target_quota_disabled():

    result = positive_quota_signal(
        sample_counts(), 0
    )

    assert result["active"] is False
    assert result["reached"] is False


def test_zero_non_target_quota_disabled():

    result = negative_quota_signal(
        sample_counts(), 0
    )

    assert result["active"] is False
    assert result["reached"] is False


def test_species_quota():

    results = check_species_quotas(
        sample_counts(),
        {"fish": 3, "shark": 2}
    )

    assert results["fish"]["reached"] is True
    assert results["shark"]["reached"] is False
    assert results["shark"]["remaining"] == 1


def test_uncertain_excluded_from_target():

    counts = sample_counts()

    result = positive_quota_signal(counts, 4)

    assert result["count"] == 3
    assert result["reached"] is False


def test_complete_quota_status():

    result = get_quota_status(
        sample_counts(),
        {"fish": 3},
        3,
        3
    )

    assert result["target"]["reached"] is True
    assert result["non_target"]["reached"] is True
    assert result["uncertain_count"] == 2
