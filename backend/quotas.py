
def positive_quota_signal(organism_counts, count_threshold):

    count = organism_counts["group"].get("target", 0)

    return {
        "count": count,
        "quota": count_threshold,
        "active": count_threshold > 0,
        "reached": (
            count_threshold > 0
            and count >= count_threshold
        )
    }


def negative_quota_signal(organism_counts, count_threshold):

    count = organism_counts["group"].get(
        "non-target", 0
    )

    return {
        "count": count,
        "quota": count_threshold,
        "active": count_threshold > 0,
        "reached": (
            count_threshold > 0
            and count >= count_threshold
        )
    }


def check_species_quotas(organism_counts, species_quotas):

    results = {}

    for species, quota in species_quotas.items():

        count = organism_counts["species"].get(
            species, 0
        )

        results[species] = {
            "count": count,
            "quota": quota,
            "active": quota > 0,
            "reached": (
                quota > 0 and count >= quota
            ),
            "remaining": max(0, quota - count)
        }

    return results


def get_quota_status(
    organism_counts,
    species_quotas,
    target_quota,
    non_target_limit
):

    return {
        "species": check_species_quotas(
            organism_counts,
            species_quotas
        ),

        "target": positive_quota_signal(
            organism_counts,
            target_quota
        ),

        "non_target": negative_quota_signal(
            organism_counts,
            non_target_limit
        ),

        "uncertain_count": organism_counts[
            "group"
        ].get("uncertain", 0)
    }
