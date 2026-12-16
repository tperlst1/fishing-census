
import cv2
import streamlit as st


def set_status(interface, quota_status):
    """Display quota completion and warning signals."""

    st.subheader("Quota Monitoring")

    target = quota_status["target"]
    non_target = quota_status["non_target"]

    if not target["active"]:
        st.info("Target quota monitoring disabled.")
    elif target["reached"]:
        st.success(
            f"TARGET QUOTA REACHED: "
            f"{target['count']} / {target['quota']}"
        )
    else:
        st.info(
            f"Target progress: "
            f"{target['count']} / {target['quota']}"
        )

    if not non_target["active"]:
        st.info("Non-target warning disabled.")
    elif non_target["reached"]:
        st.error(
            f"NON-TARGET WARNING: "
            f"{non_target['count']} / {non_target['quota']}"
        )
    else:
        st.success(
            f"Non-target count: "
            f"{non_target['count']} / {non_target['quota']}"
        )

    if quota_status["uncertain_count"] > 0:
        st.warning(
            f"Manual review required: "
            f"{quota_status['uncertain_count']} uncertain detections."
        )

    st.subheader("Individual Species Quotas")

    for species, data in quota_status["species"].items():

        if not data["active"]:
            st.write(f"{species.title()}: Not monitored")

        elif data["reached"]:
            st.success(
                f"{species.title()}: "
                f"{data['count']} / {data['quota']}"
            )

        else:
            st.info(
                f"{species.title()}: "
                f"{data['count']} / {data['quota']} "
                f"({data['remaining']} remaining)"
            )


def count_organisms(interface, organism_counts):
    """Display total and individual species counts."""

    st.subheader("Organism Counts")

    species = organism_counts["species"]
    groups = organism_counts["group"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total", sum(species.values()))
    col2.metric("Target", groups.get("target", 0))
    col3.metric("Non-target", groups.get("non-target", 0))
    col4.metric("Uncertain", groups.get("uncertain", 0))

    st.subheader("Counts by Species")

    for name, count in sorted(species.items()):
        st.write(f"**{name.title()}**: {count}")


def mark_up(interface, annotated_image):
    """Display annotated image in the Streamlit interface."""

    rgb_image = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        rgb_image,
        caption="Fishing Census Detection Results",
        use_container_width=True
    )
