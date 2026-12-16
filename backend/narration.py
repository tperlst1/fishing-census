
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from openai import OpenAI
from kokoro import KPipeline


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"


def results_summary(
    organism_counts,
    LLM_model=None,
    quota_status=None
):
    """Generate an LLM catch report."""

    client = OpenAI()

    model = LLM_model or os.getenv(
        "OPENAI_MODEL",
        "gpt-4.1-mini"
    )

    species_counts = dict(organism_counts["species"])
    group_counts = dict(organism_counts["group"])

    prompt = f"""
    You are the Fishing Census reporting assistant.

    Analyze these marine organism detection results.

    SPECIES COUNTS:
    {species_counts}

    GROUP COUNTS:
    {group_counts}

    QUOTA STATUS:
    {quota_status}

    Generate a concise spoken catch report.

    Include:
    - Total detections.
    - Counts for each species.
    - Target and non-target totals.
    - Uncertain detections.
    - Quota completion status.
    - Remaining quotas.

    Do not invent data or claim uncertain detections
    have been positively identified.

    Clearly distinguish detected quantities from
    regulatory catch limits.
    """

    response = client.responses.create(
        model=model,
        input=prompt
    )

    return response.output_text


def narration(
    summary_text,
    kokoro_model=None,
    voice=None,
    output_path=None
):
    """Generate audio from the catch report."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    language = os.getenv("KOKORO_LANGUAGE", "a")

    selected_voice = voice or os.getenv(
        "KOKORO_VOICE",
        "af_heart"
    )

    pipeline = kokoro_model or KPipeline(
        lang_code=language
    )

    if output_path is None:
        output_path = OUTPUT_DIR / "catch_summary.wav"

    output_path = Path(output_path)

    if not output_path.is_absolute():
        output_path = ROOT / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    segments = []

    for result in pipeline(
        summary_text,
        voice=selected_voice,
        speed=1.0
    ):

        if result.audio is not None:

            audio = result.audio

            if hasattr(audio, "cpu"):
                audio = audio.cpu().numpy()

            segments.append(np.asarray(audio))

    if not segments:
        raise RuntimeError(
            "Kokoro did not generate audio."
        )

    audio = np.concatenate(segments)

    sf.write(
        str(output_path),
        audio,
        24000
    )

    return str(output_path)
