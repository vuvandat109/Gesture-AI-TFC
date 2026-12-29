# Gesture AI TF-C

**Web-based hand gesture recognition using Time-Frequency Consistency (TF-C) and smartphone motion sensors.**

[![Application and PostgreSQL tests](https://github.com/vuvandat109/Gesture-AI-TFC/actions/workflows/tests.yml/badge.svg)](https://github.com/vuvandat109/Gesture-AI-TFC/actions/workflows/tests.yml)
[![Docker CI/CD](https://github.com/vuvandat109/Gesture-AI-TFC/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/vuvandat109/Gesture-AI-TFC/actions/workflows/docker-publish.yml)

Gesture AI TF-C is a Flask application that classifies motion recordings into five gesture classes: **Up, Down, Left, Right, and Circle**. It uses a six-channel TF-C model with noise-scaled CNNs and a spectral classifier to return a predicted gesture and per-class probabilities. Users can register, sign in, and upload compatible Sensor Logger recordings.

The project builds on [Gesture-AI-Web](https://github.com/vuvandat109/Gesture-AI-Web). The previously used PCA classifier is retained as a comparison baseline, while the deployed inference bundle uses TF-C. **A trained inference bundle is included, so retraining is not required to start the application.**

> **Research limitation:** The hybrid correctly classified **641 of 1,040** held-out windows (**61.63%**). The evaluation data includes augmented or synthetic-derived windows, and original recording/session identifiers are incomplete. These results are **not** evidence of generalization to independent users or devices.

## Contents

- [Features](#features)
- [Architecture and model](#architecture-and-model)
- [Experimental results](#experimental-results)
- [Quick start](#quick-start)
- [Input data and usage](#input-data-and-usage)
- [API endpoints](#api-endpoints)
- [Configuration and account storage](#configuration-and-account-storage)
- [Deployment](#deployment)
- [Training and evaluation](#training-and-evaluation)
- [Testing](#testing)
- [Repository layout](#repository-layout)
- [References](#references)

## Features

- Five-class gesture classification: **Up, Down, Left, Right, Circle**.
- Six sensor channels: three accelerometer axes and three gyroscope axes.
- **CSV**, **TXT**, and Sensor Logger **ZIP** uploads.
- Predicted gesture, confidence, and five probabilities for the selected file.
- Account registration, login, and logout; Werkzeug password hashing and CSRF-token checks.
- SQLite for local development and PostgreSQL for durable account storage.
- Flask JSON API, browser interface, automated tests, and Docker-based deployment.

## Architecture and model

The inference pipeline is:

```text
Sensor Logger recording
        |
        v
Parse and align accelerometer + gyroscope data
        |
        v
Validate six channels and resample/select 178 time steps
        |
        v
Per-window normalization
        |
        v
TF-C time-domain and frequency-domain encoders
        |
        v
Supervised classification head + parallel temporal CNN scores from the normalized input
        |
        v
Five class probabilities + predicted gesture
```

TF-C is based on self-supervised contrastive pre-training across time and frequency representations, followed by supervised fine-tuning. The implementation is a six-channel adaptation of the TF-C approach described by Zhang et al. (2022).

| Property | Value |
| --- | --- |
| Model | TF-C, temporal CNNs and spectral classifier |
| Framework | PyTorch |
| Input window | 178 time steps × 6 channels |
| Channels | `acc_x`, `acc_y`, `acc_z`, `gyro_x`, `gyro_y`, `gyro_z` |
| Classes | `up`, `down`, `left`, `right`, `circle` |
| Inference bundle | `models/gesture_real_v1.joblib`, `models/temporal.pt`, `models/experts.pt`, `models/frequency.pt`, `models/hybrid_report.json` |
| Previous baseline | PCA model archived under `models/baseline_pca/` |

## Experimental results

The [hybrid report](models/hybrid_report.json) compares model versions on the same grouped test split. The training protocols differ. The CNNs use 3,120 training windows plus **20,800 extra supervised labels** from the pretraining provenance manifest. TF-C pretraining itself remains self-supervised. No model uses metadata as inference features.

| Metric | TF-C | Previous hybrid | First fusion | Current fusion |
| --- | ---: | ---: | ---: | ---: |
| Correct / 1,040 | 544 | 601 | 636 | 641 |
| Accuracy | 52.31% | 57.79% | 61.15% | 61.63% |
| Macro F1 | 52.94% | 58.28% | 61.31% | 61.86% |
| Mean top probability | 54.54% | 59.38% | 64.35% | 65.55% |
| Top-label calibration error (10 equal bins) | 6.66% | 4.07% | 4.88% | 5.03% |
| Negative log likelihood | 1.173 | 1.038 | 0.919 | 0.894 |
| Brier score | 0.578 | 0.514 | 0.453 | 0.440 |

All 1,040 windows count toward accuracy. Exceeding 70% requires 729 correct. Compared with the previous release, 36 errors were corrected and 31 new errors appeared. A paired bootstrap over the 200 known ancestor groups (10,000 resamples, seed 42) gives a 95% interval of −1.06 to +2.03 percentage points for the change. This small gain may reflect sampling variation. Below 70% confidence, the API sets recommend_retry without displaying a prompt. Of 480 windows at or above that threshold, 458 were correct. The same test set has been used across releases. Confidence increased and calibration error rose slightly. Evaluate on new recording sessions before relying on the probabilities.

### Reproducing the fusion

The first two scores come from TF-C and the average of the original temporal CNNs. Four CNNs normalize by RMS first differences and optionally remove linear drift or a moving average. A class-conditional model compares discrete cosine coefficients 1–59 against low-rank signal subspaces, using coefficients 80–177 to estimate noise. A residual CNN supplies the final score. All branches consume one six-channel window at a time. The eight nonnegative coefficients and five class biases in the report were fitted by regularized cross-entropy on validation. The old weights and temperature are retained for historical reference only.

The final stage combines this first prediction with four multilayer perceptrons and a five-component Gaussian mixture per class. Features come from noise-normalized discrete cosine coefficients, excluding the constant component. Two networks and the mixture use PCA fitted on training data. The final weights minimize regularized validation log loss. Grouped cross-validation of those final weights alone reached 64.13%. Earlier model selection also used validation, so this is a calibration diagnostic.

Keep the bundled base TF-C, temporal.pt and experts.pt. With the original Kaggle data.zip, run `python train_frequency.py data.zip candidate` for validation. Add `--evaluate` for a final run that saves predictions and the report alongside frequency.pt. Replace those three files together under models/ in a separate checkout. To rebuild the earlier fusion first, run `python train_experts.py data.zip intermediate --evaluate`, install its experts.pt, report and predictions, then rebuild the frequency stage. Verify with `python scripts/verify_tfc_release.py` and `python scripts/verify_dataset_inference.py --data data.zip --all`. Training used PyTorch 2.16.0+cpu. Numerical results may vary by runtime. The earlier `build_hybrid.py` reproduces the two-CNN baseline only.

### Base TF-C results

These figures describe the [base checkpoint](models/training_report.json).

| Metric | Recorded value |
| --- | ---: |
| Total windows | 26,000 |
| Self-supervised pre-training windows | 20,800 |
| Labeled fine-tuning windows | 5,200 |
| Training / validation / test | 3,120 / 1,040 / 1,040 |
| Pre-training / fine-tuning epochs | 40 / 40 |
| Selected fine-tuning epoch | 31 |
| Validation accuracy with shift averaging | 54.13% |
| Held-out test accuracy | **52.31%** |
| Held-out test macro-F1 | **52.94%** |
| Original TF-C on the same split | 39.62% |
| Historical PCA accuracy (different split) | **49.23%** |

The dataset contains augmented and synthetic-derived examples. Incomplete original participant/session metadata means some shared source ancestry cannot be excluded. See [Training and evaluation notes](docs/TFC_RETRAINING.md) and [validation selection](models/selection.json) for reproducibility details.

## Quick start

### Prerequisites

- **Python 3.12** (64-bit)
- **Git**
- Internet access to install the dependencies in `requirements.txt`

Clone the project:

```bash
git clone https://github.com/vuvandat109/Gesture-AI-TFC.git
cd Gesture-AI-TFC
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/verify_tfc_release.py
.\.venv\Scripts\python.exe app.py
```

### macOS / Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/verify_tfc_release.py
.venv/bin/python app.py
```

Open **http://127.0.0.1:5000**.

For local development, the application uses SQLite if `DATABASE_URL` is not configured. For stable sessions across restarts, set a fixed `SECRET_KEY` in your environment before launching the app. The application does **not** automatically load a `.env` file.

## Input data and usage

1. Open the web app and create an account.
2. Sign in using your account credentials.
3. Select a supported sensor recording.
4. Choose **Run prediction**.
5. Review the predicted gesture, its confidence and the five class probabilities. Choosing a new file clears the previous result.

### Supported input formats

| Format | Required contents |
| --- | --- |
| `CSV` / `TXT` | A single gesture recording with `acc_x`, `acc_y`, `acc_z`, `gyro_x`, `gyro_y`, `gyro_z` columns |
| Sensor Logger `ZIP` | Exactly one `Accelerometer.csv` and one `Gyroscope.csv`, including timestamps and `x`, `y`, `z` readings |

Input must contain **20–10,000 valid sensor rows** and finite numeric readings. The two ZIP sensor streams are time-aligned before inference. The model normalizes the signal and prepares a window of 178 time steps.

The application upload limit is **5 MiB locally** or **4 MiB on Vercel**. Upload a single gesture trial, not the complete training dataset.

## API endpoints

| Method | Endpoint | Purpose | Authentication |
| --- | --- | --- | --- |
| `GET` | `/` | Application interface and CSRF token | No |
| `GET` | `/api/health` | Model and account-storage status | No |
| `POST` | `/api/register` | Create an account | No |
| `POST` | `/api/login` | Authenticate a user | No |
| `POST` | `/api/logout` | End the current session | Session |
| `POST` | `/api/predict` | Classify a sensor file | Yes |

All `POST` requests require the current session's `X-CSRF-Token` header. Registration and login accept JSON credentials; prediction accepts a multipart upload under the `file` field. Successful registration does not log in automatically.

Both `GET /api/health` and `POST /api/predict` return `accuracy` in percent, `test_correct` and `test_samples` from the loaded hybrid evaluation. These fields are null when the evaluation is missing or inconsistent. The health field `heldout_test_accuracy` is the original fraction. The interface displays `confidence`, the highest class probability for the uploaded file. Held-out accuracy remains available through the API.

For deployment verification, request `GET /api/health`. A healthy model reports `model_ready: true`; persistent PostgreSQL storage reports `account_storage: "postgresql"`. The health endpoint alone does not prove that registration and persistence work end-to-end.

## Configuration and account storage

Configure environment variables in your host's project settings (or your local shell); **never commit real credentials**.

| Variable | Required in production? | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Yes, for persistent accounts | PostgreSQL connection URL (for example, from Neon) |
| `SECRET_KEY` | Yes | Stable secret for Flask sessions and CSRF protection |
| `COOKIE_SECURE` | Yes for HTTPS | Set to `1` on HTTPS deployments |
| `DATABASE_PATH` | Optional, SQLite only | Local SQLite database path |
| `VERCEL_SUPPORT_LARGE_FUNCTIONS` | When required by bundle size | Vercel large-function opt-in; see deployment guide |

Generate a secret locally:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

**Important:** On Vercel and other ephemeral filesystems, SQLite account files may disappear between invocations or deployments. Configure a reachable PostgreSQL database before accepting real user registrations. If PostgreSQL is configured but unavailable, the app does not silently fall back to SQLite.

For data migration from an existing SQLite database, see [Account storage and migration](docs/ACCOUNT_STORAGE.md). Existing SQLite accounts are **not** migrated automatically.

## Deployment

### Vercel

1. Import `vuvandat109/Gesture-AI-TFC` into Vercel.
2. Keep the repository root as the project root; the repository specifies Python **3.12**.
3. Set `DATABASE_URL`, `SECRET_KEY`, and `COOKIE_SECURE=1`.
4. If the build exceeds the regular function-size limit, review `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` and your plan/runtime eligibility.
5. Deploy, then verify `/api/health`, account registration, login after redeployment, and a sample prediction.

Training checkpoints and development files are excluded from the Vercel package where possible; the TF-C inference bundle is retained. Deployment success and database durability must still be tested on the actual hosted URL.

See the [Vercel deployment guide](docs/VERCEL_DEPLOYMENT.md).

### Render

Create a Python web service with:

**Build command**
```bash
pip install -r requirements.txt && python scripts/verify_tfc_release.py
```

**Start command**
```bash
python -m gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120
```

Set `DATABASE_URL`, `SECRET_KEY`, and `COOKIE_SECURE=1` in the service's environment. A persistent PostgreSQL instance is required for accounts to survive redeployment when no durable SQLite disk is attached.

### Docker

```bash
docker build -t gesture-ai-tfc .
docker run --rm -p 5000:5000 -e SECRET_KEY=replace-with-a-private-secret gesture-ai-tfc
```

The image exposes port 5000 and defines a health check. The Dockerfile sets the SQLite path to `/data/users.db`; mount persistent storage at `/data` or configure `DATABASE_URL` if account persistence is required. Do not use the illustrative secret in production.

## Training and evaluation

To repeat the tuning runs, download the [Sensor Logger dataset](https://www.kaggle.com/datasets/vuvandat000099/sensor-logger-dataset) as `data.zip`. Use an empty working directory for run outputs. From the repository root, the following commands reuse the bundled pre-trained TF-C weights and fixed partition. They write the candidate release to `staged/` and leave the packaged model unchanged.

```bash
python tune_tfc.py --data data.zip --output centered --baseline mean --threads 4
python tune_tfc.py --data data.zip --output edges --baseline edges --threads 3
python select_tfc.py data.zip centered edges
python export_tuned.py data.zip staged
```

A replacement TF-C checkpoint requires rebuilding the hybrid against that checkpoint in a separate checkout before installing the complete release. Run `python scripts/verify_tfc_release.py` to validate the installed release. Run `python scripts/verify_dataset_inference.py --data data.zip --all` for an authenticated local Flask check of every held-out CSV, using only the six sensor columns. The original `train_tfc.py` trains both stages with the earlier per-window normalization. The tuned model uses per-window offset removal (edges), train-only channel scales, a nine-sample moving average and the mean logits across 5 shifts of the same window. Training results can vary between PyTorch versions and hardware.

The training process uses self-supervised time/frequency contrastive pre-training followed by full-network supervised fine-tuning. The repository contains model weights, checkpoints, training history, and recorded metrics. Training can require substantial time and memory; **normal application use does not require retraining**.

- [Training details](docs/TFC_RETRAINING.md)
- [Training report](models/training_report.json)
- [Historical release validation (original model)](docs/RELEASE_VALIDATION.json)
- [Dataset listing](https://www.kaggle.com/datasets/vuvandat000099/sensor-logger-dataset)

## Testing

The GitHub Actions workflows run the application, PostgreSQL, TF-C, UI, and Docker checks. Run the main local checks from the repository root:

```bash
python scripts/verify_tfc_release.py
python tests/test_tfc.py
python tests/test_tfc_release.py
python -m unittest test_sensor_model.py
python tests/test_application.py
node tests/test_auth_ui.js
python tests/acceptance_probe.py
```

For live PostgreSQL integration tests, supply a **disposable test database** via `TEST_DATABASE_URL`, then run:

```bash
python tests/test_postgres_live.py
```

To run the packaged functional and defensive test suites:

```bash
python tests/submission/run.py functional
python tests/submission/run.py defense
python tests/submission/run.py all --json evidence/results.json
```

The historical `scripts/verify_preserved_assets.py` compares files against an archived source manifest; it is **not** part of the current application CI gate, because the original hashes can differ from intentionally updated files.

## Repository layout

```text
Gesture-AI-TFC/
├── app.py                    # Flask app and API routes
├── account_store.py          # SQLite/PostgreSQL user storage
├── sensor_input.py           # Input parsing and constraints
├── sensor_model.py           # Six-channel motion preprocessing
├── tfc_model.py              # TF-C architecture and inference adapter
├── train_tfc.py              # TF-C training entry point
├── requirements.txt          # Python dependencies
├── Dockerfile                # Container image definition
├── Procfile                  # Web-service process definition
├── models/                   # TF-C artifacts and PCA baseline
├── static/                   # Frontend assets
├── templates/                # Flask templates
├── scripts/                  # Verification and migration utilities
├── tests/                    # Automated and submission test suites
├── docs/                     # Training, deployment, and testing docs
└── .github/workflows/        # CI and Docker workflows
```

## References

1. Zhang, X., Zhao, Z., Tsiligkaridis, T., & Zitnik, M. (2022). *Self-Supervised Contrastive Pre-Training for Time Series via Time-Frequency Consistency*. [arXiv:2206.08496](https://arxiv.org/abs/2206.08496).
2. [Official TF-C implementation](https://github.com/mims-harvard/TFC-pretraining).
3. [Original Gesture-AI-Web project](https://github.com/vuvandat109/Gesture-AI-Web).

---

**Project repository:** [vuvandat109/Gesture-AI-TFC](https://github.com/vuvandat109/Gesture-AI-TFC)

### Demo controls

After signing in, open the account menu and select **Demo 5 cử chỉ**. Use **Dừng demo**, Escape, or choose another file to interrupt playback. **Giọng đọc** enables Vietnamese browser speech for this page. Voice availability depends on the browser and installed voices. The displayed duration measures preprocessing and model inference on the server and excludes network time.

The five CSVs under `static/demo/` are illustrative simulations derived from class averages of the first 4,000 pretraining windows with added Gaussian noise. They were selected for correct recognition. Each is sent through the regular authenticated prediction API. These demonstration examples are unsuitable for estimating accuracy.
