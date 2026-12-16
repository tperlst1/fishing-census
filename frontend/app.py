
import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

from backend.detector import create_detection_model
from backend.classifier import create_classification_model
from backend.annotation import annotate
from backend.quotas import get_quota_status
from backend.narration import results_summary, narration

from frontend.components import (
    set_status,
    count_organisms,
    mark_up
)


st.set_page_config(
    page_title="Fishing Census",
    page_icon="🐟",
    layout="wide"
)


@st.cache_resource
def load_models():

    detector = create_detection_model()
    classifier = create_classification_model()

    return detector, classifier


def main():

    st.title("🐟 Fishing Census")

    st.caption(
        "AI-powered marine species detection, "
        "classification, and catch quota monitoring."
    )

    st.divider()

    classification_model = create_classification_model()

    species_list = list(classification_model.keys())

    # -------------------------------------
    # 1. Quota configuration
    # -------------------------------------

    st.header("1. Configure Catch Quotas")

    st.write(
        "Set desired species quantities before "
        "analyzing the fishing-haul image."
    )

    species_quotas = {}

    columns = st.columns(3)

    for index, species in enumerate(species_list):

        with columns[index % 3]:

            species_quotas[species] = st.number_input(
                f"{species.title()} quota",
                min_value=0,
                value=0,
                step=1,
                key=f"quota_{species}"
            )

    col1, col2 = st.columns(2)

    with col1:
        target_quota = st.number_input(
            "Total target quota",
            min_value=0,
            value=10,
            step=1
        )

    with col2:
        non_target_limit = st.number_input(
            "Non-target warning threshold",
            min_value=0,
            value=5,
            step=1
        )

    st.divider()

    # -------------------------------------
    # 2. Image upload
    # -------------------------------------

    st.header("2. Upload Fishing-Haul Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is None:
        st.info("Upload an image to begin.")
        return

    file_bytes = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Unable to read uploaded image.")
        return

    st.image(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        caption="Original Fishing-Haul Image",
        use_container_width=True
    )

    # -------------------------------------
    # 3. Run analysis
    # -------------------------------------

    st.header("3. Analyze Fishing Haul")

    if st.button(
        "Run Fishing Census Analysis",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Loading models and detecting organisms..."
            ):

                detector, classifier = load_models()

                annotated, detections, counts = annotate(
                    image,
                    detector,
                    classifier
                )

                st.session_state["analysis"] = {
                    "annotated": annotated,
                    "detections": detections,
                    "counts": counts
                }

                st.session_state.pop("summary", None)
                st.session_state.pop("audio", None)

        except Exception as error:

            st.error(f"Analysis failed: {error}")
            return

    # -------------------------------------
    # 4. Display results
    # -------------------------------------

    analysis = st.session_state.get("analysis")

    if analysis is None:
        return

    counts = analysis["counts"]

    quota_status = get_quota_status(
        counts,
        species_quotas,
        target_quota,
        non_target_limit
    )

    st.divider()

    st.header("4. Detection Results")

    mark_up(st, analysis["annotated"])

    count_organisms(st, counts)

    set_status(st, quota_status)

    with st.expander("Individual Detection Records"):

        st.dataframe(
            analysis["detections"],
            use_container_width=True
        )

    # -------------------------------------
    # 5. Generate LLM report
    # -------------------------------------

    st.divider()

    st.header("5. Generate Catch Narrative")

    if st.button(
        "Generate Audio Report",
        use_container_width=True
    ):

        try:

            with st.spinner("Generating catch narrative..."):

                summary = results_summary(
                    counts,
                    LLM_model=os.getenv(
                        "OPENAI_MODEL",
                        "gpt-4.1-mini"
                    ),
                    quota_status=quota_status
                )

                st.session_state["summary"] = summary

            with st.spinner("Generating Kokoro audio..."):

                audio_path = narration(
                    summary,
                    voice=os.getenv(
                        "KOKORO_VOICE",
                        "af_heart"
                    )
                )

                st.session_state["audio"] = audio_path

        except Exception as error:

            st.error(f"Report generation failed: {error}")

    # -------------------------------------
    # 6. Audio playback
    # -------------------------------------

    if "summary" in st.session_state:

        st.subheader("Generated Catch Summary")

        st.write(st.session_state["summary"])

    if "audio" in st.session_state:

        st.subheader("Audio Narration")

        with open(
            st.session_state["audio"],
            "rb"
        ) as audio_file:

            st.audio(
                audio_file.read(),
                format="audio/wav"
            )


if __name__ == "__main__":
    main()
