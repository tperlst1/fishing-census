
# Fishing Census

### AI-Powered Marine Species Detection and Catch Quota Monitoring

Fishing Census is a Python-based computer vision application
designed to identify marine organisms, classify target and
non-target species, monitor catch quotas, and generate
automated audio reports.

## Features

- YOLO marine organism detection
- Bounding-box image annotation
- Species-level identification
- Target/non-target classification
- Uncertain classification below 75% confidence
- Individual species quotas
- Overall target quota monitoring
- Non-target warning thresholds
- OpenAI-generated catch summaries
- Kokoro text-to-speech narration
- Interactive Streamlit dashboard
- Automated unit testing
- GitHub Actions integration

## Repository Structure

```text
fishing-census/
├── backend/
├── frontend/
├── training/
├── config/
├── tests/
├── models/
├── datasets/
├── image_assets/
├── outputs/
├── .github/workflows/
├── .env.example
├── .gitignore
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.11 recommended
- pip
- Roboflow API credentials
- OpenAI API credentials
- CPU or CUDA-compatible PyTorch installation

## Installation

Docker Container Image Name: nvcr.io/nvidia/l4t-ml:r36.2.0-py3

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd fishing-census
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

Windows:

```bash
.venv\Scripts\activate
```

Mac/Linux:

```bash
source .venv/bin/activate
```

Install PyTorch according to your hardware.

Install project dependencies:

```bash
pip install -r requirements.txt
```

Install Kokoro's required system and language dependencies.

## Environment Configuration

Copy `.env.example` to `.env`.

Configure:

- ROBOFLOW_API_KEY
- OPENAI_API_KEY
- OPENAI_MODEL

Never commit `.env` to GitHub.

## Dataset

Initial detection dataset:

Brad Dwyer - Aquarium Combined

https://universe.roboflow.com/brad-dwyer/aquarium-combined/dataset/6

Dataset version: 6

Format: YOLO

License: CC BY 4.0

The initial dataset is intended for development
and pipeline validation.

Additional fishing-haul training imagery is required
for reliable deployment in real fishing environments.

## Model Training

Run:

```bash
python training/train.py
```

The trained model is saved to:

```text
models/best.pt
```

## Model Evaluation

Run:

```bash
python training/evaluate.py
```

## Launch Application

Run from the repository root:

```bash
streamlit run frontend/app.py
```

## Automated Testing

Run:

```bash
pytest -v
```

GitHub Actions automatically runs the unit tests
on pushes and pull requests.

## Application Workflow

1. Configure species-specific quotas.
2. Configure overall target and non-target thresholds.
3. Upload a fishing-haul image.
4. Detect organisms using YOLO.
5. Review annotated bounding boxes.
6. Review species counts and group totals.
7. Review quota status.
8. Generate an LLM catch summary.
9. Generate and play Kokoro audio narration.

## Important Limitations

- The initial dataset is not representative of
  commercial fishing-haul conditions.
- The 75% threshold is a model confidence filter,
  not a guarantee of 75% classification accuracy.
- Uncertain detections require manual review.
- Target/non-target assignments must be configured
  for the intended fishery.
- Still-image analysis does not provide unique
  organism tracking across multiple images.
- The application is not a substitute for
  regulatory catch verification.

## Security

API credentials must be stored in environment
variables and excluded from version control.

Model weights and downloaded datasets should be
managed separately from the source repository.

## Video Demo

Here is a brief video demonstration of the application; please note that this is a developing prototype.

https://github.com/user-attachments/assets/ac5d0d56-b423-4a1e-9b36-838a910b4465

## Licensing

Review the LICENSE file and the individual
licenses of third-party models, datasets,
and dependencies.

## Project Status

Initial development.

The repository includes the application architecture,
source modules, automated unit tests, and CI configuration.

Full deployment requires model training,
environment setup, and integration testing.

## References

ChatGPT assisted with code development, troubleshooting, and integration.

Video Demo Fishing Haul Picture (Synthetic):

- DeepAI. (2025). AI image generator. DeepAI. https://deepai.org/machine-learning-model/text2img

Dataset and Associated Project:
- Roboflow. (2023, September). Aquarium Combined Dataset. Roboflow Universe. Retrieved from https://universe.roboflow.com/brad-dwyer/aquarium-combined
