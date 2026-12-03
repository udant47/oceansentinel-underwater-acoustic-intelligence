# OceanSentinel: Underwater Acoustic Intelligence

![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit 1.52](https://img.shields.io/badge/streamlit-1.52-FF4B4B?logo=streamlit&logoColor=white)
![Data licence: CC BY-NC-SA 4.0](https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey)
[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://oceansentinel.streamlit.app)

**AI-assisted analysis of archived hydrophone recordings.** OceanSentinel detects Southern Resident killer
whale (SRKW) calls, rejects sounds that are unfamiliar to its classifier, turns window scores into timed
events, scores acoustic anomalies against background, explains its decisions, and presents everything in an
eight-page Streamlit dashboard with CSV/PDF reports.

> **Scope, stated up front.**
> * The deployed classifier is **SRKW vs not-SRKW**. There is no humpback or vessel classifier; those appear
>   only as human annotations.
> * All labelled data comes from **one Orcasound hydrophone site**; no cross-site generalisation is claimed.
> * It analyses **archived or uploaded recordings**. It is **not** a live ocean-monitoring system.
> * Anomaly scores measure distance from training background; they **do not identify species**.

Status: research prototype, Phases 0-10 complete. Main report: [`docs/FINAL_PROJECT_REPORT.md`](docs/FINAL_PROJECT_REPORT.md).

## Contents

1. [Problem statement](#problem-statement)
2. [Key features](#key-features)
3. [Architecture](#architecture)
4. [Workflow (Phases 0-10)](#workflow-phases-0-10)
5. [Technologies](#technologies)
6. [Datasets and licences](#datasets-and-licences)
7. [Models](#models)
8. [Verified results](#verified-results)
9. [Dashboard screenshots](#dashboard-screenshots)
10. [Installation](#installation)
11. [Run locally](#run-locally)
12. [Cloud demo](#cloud-demo)
13. [Limitations](#limitations)
14. [Future work](#future-work)
15. [Repository structure](#repository-structure)
16. [References and credits](#references-and-credits)

## Problem statement

Hydrophones record far more audio than people can listen to. Killer-whale calls have to be found inside
hours of background noise, vessel noise and other species. A useful assistant must:
* say *when* calls occur, not only *whether*;
* admit when a sound is outside what it was trained on;
* flag unusual audio for a human to review;
* show *why* it made a decision.

OceanSentinel builds that workflow from pretrained audio models. Every step is measured on
recording-grouped held-out data, choices are made on validation, and the test split is used once with frozen,
hash-verified configurations.

## Key features

* **SRKW window detection:** p(SRKW) for every 5 s window (1 s hop), temperature-scaled.
* **Open-set rejection:** windows far from the classifier's training data are marked *potentially unfamiliar*
  instead of being forced into a class.
* **Temporal events:** SRKW events, unfamiliar segments and anomaly events with recording-relative start and
  end times.
* **Anomaly scoring:** kNN distance to the training background with nearest-reference explanations.
* **Explainable AI:** Perch-CAM and STFT occlusion maps with deletion-based faithfulness checks.
* **Dashboard:** Overview, Recordings, Acoustic Timeline, Event Explorer, Anomaly Detection, Explainable AI,
  Analytics and Reports (CSV and PDF).
* **Uploads (local installation):** analyse a new WAV/FLAC/OGG/AIFF file with the same frozen pipeline.

## Architecture

```mermaid
flowchart LR
  A[audio] --> B[preprocess: channel rule, resample, QC]
  B --> C[5 s windows, 1 s hop]
  C --> D["Perch 2.0 (TensorFlow env)"]
  D --> E[1536-d embedding]
  E --> F[SRKW head: LR + temperature]
  E --> G[open-set kNN-1]
  E --> H[anomaly kNN-20]
  F & G --> I[window state]
  I --> J[SRKW events / unfamiliar segments]
  H --> K[anomaly events]
  J & K --> L[Streamlit dashboard + CSV/PDF]
  E --> M[XAI: Perch-CAM, occlusion]
  M --> L
```

Perch runs in a TensorFlow environment (`.venv-tf`). Everything else runs in a second environment (`.venv`:
PyTorch, scikit-learn, Streamlit). The two exchange HDF5/npz files, and the dashboard calls a small Perch
worker (`scripts/dashboard_tf_worker.py`) by subprocess. Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Workflow (Phases 0-10)

| Phase | Work | Report |
|---|---|---|
| 0 | Environments, hardware audit, project skeleton | `docs/PHASE0_REPORT.md` |
| 1 | Dataset acquisition: licences, checksums, verified annotations, grouped splits | `docs/PHASE1_REPORT.md` |
| 2 | Preprocessing: channel rule, resampling, QC, windowing | `docs/PHASE2_REPORT.md` |
| 3 | Embedding extraction: Perch 2.0, PANNs CNN14, AST | `docs/PHASE3_REPORT.md` |
| 4A / 4B | Backbone benchmark; SRKW head selection and calibration | `docs/PHASE4A_REPORT.md`, `docs/PHASE4B_REPORT.md` |
| 5 | Open-set recognition (kNN-1 cosine) | `docs/PHASE5_REPORT.md` |
| 6 | Temporal event detection (rule-based segmentation) | `docs/PHASE6_REPORT.md` |
| 7 | Anomaly detection (kNN-20 against background) | `docs/PHASE7_REPORT.md` |
| 8 | Explainable AI (Perch-CAM, occlusion, AST Integrated Gradients) | `docs/PHASE8_REPORT.md` |
| 9 | Streamlit dashboard and reports | `docs/PHASE9_REPORT.md` |
| 10 | Final audit: data integrity, metric reproduction, performance, security | `docs/PHASE10_*.md` |

## Technologies

* **Python 3.11** on Windows 11 (development machine: Ryzen 5 7535HS, 15 GB RAM, RTX 4050 6 GB).
* **TensorFlow 2.22** for the Perch 2.0 SavedModel (CPU).
* **PyTorch 2.14** for the PANNs and AST benchmarks and AST Integrated Gradients.
* **scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1** for heads, kNN detectors and statistics.
* **h5py, soundfile, PyYAML** for the embedding stores, audio I/O and configs.
* **Streamlit 1.52.2, Plotly 6.5.0, pandas 2.3.3, Matplotlib 3.11.2** for the dashboard and PDF reports.
* **pytest** for the test suite.

## Datasets and licences

| Source | Recordings | Content | Licence |
|---|---|---|---|
| Orcasound (Pod.Cast, humpback, vessels, sperm whale) | 105 | SRKW call annotations, humpback Raven annotations, vessel passages, sperm-whale clips (unverified) | CC BY-NC-SA 4.0 (non-commercial, share-alike) |
| MBARI Pacific Sound | 8 | unlabelled 10-minute samples (exploratory) | CC BY 4.0 |

* 113 recordings, 8.44 h, 1.94 GB. Splits by recording group: train 54, val 26, test 23, unknown_eval 2,
  unlabeled 8 recordings. Integrity: [`docs/PHASE10_DATA_INTEGRITY_REPORT.md`](docs/PHASE10_DATA_INTEGRITY_REPORT.md).
* **This repository does not contain the full dataset.** It contains the manifests (sources, licences,
  SHA-256), six 61 s Orcasound Pod.Cast demo clips (see
  [`data/raw/orcasound_podcast/DEMO_AUDIO_ATTRIBUTION.md`](data/raw/orcasound_podcast/DEMO_AUDIO_ATTRIBUTION.md)),
  and the Perch embeddings the dashboard needs. What is excluded and how to rebuild it:
  [`docs/DEPLOYMENT_REPOSITORY_AUDIT.md`](docs/DEPLOYMENT_REPOSITORY_AUDIT.md).

## Models

| Model | Role | Status |
|---|---|---|
| Perch 2.0 (Google, CPU SavedModel) | embedding backbone for all deployed components | pretrained, frozen |
| StandardScaler + L2 logistic regression, temperature T = 1.60 | SRKW vs not-SRKW window classifier | trained on train split, frozen |
| kNN-1 cosine (1,478 train windows) | open-set unfamiliarity, threshold 0.640 | frozen |
| Rule-based segmentation | SRKW events (at least 3 positive windows, 2 s shrink) | chosen on validation, frozen |
| kNN-20 Euclidean (2,186 background windows) | anomaly score, threshold 53.16 | chosen on validation, frozen |
| AST (MIT, AudioSet) | challenger backbone; Integrated Gradients study | benchmark only |
| PANNs CNN14 | backbone benchmark | benchmark only |

## Verified results

Test split unless noted. Every headline number was recomputed from saved predictions in Phase 10
([`docs/PHASE10_METRIC_REPRODUCIBILITY.md`](docs/PHASE10_METRIC_REPRODUCIBILITY.md)).

| Component | Result |
|---|---|
| SRKW window detection | PR-AUC 0.918, ROC-AUC 0.919, macro F1 0.860, SRKW recall 0.841, FPR 0.121 (validation: PR-AUC 0.899, macro F1 0.853) |
| Open set (humpback calls as unknown) | AUROC 0.955; 86 % of humpback call windows rejected; 8.8 % false rejection of known windows |
| SRKW bout events | F1 0.426 at IoU 0.3 (0.574 at IoU 0.1); 61.7 false positives per annotated hour (validation F1 0.563) |
| Anomaly (activity vs background) | AUROC 0.909 SRKW vs background; background flag rate 12 % on test vs 2.6 % on validation (the threshold does not transfer across days) |
| Explanations | deleting the top 12.5 % occlusion cells drops median p from 0.99 to 0.019 (random cells: 0.97); paired drop 0.74, CI 0.64-0.80 (48 windows, 18 recordings) |

All numbers come from one hydrophone site and few recording days, so the confidence intervals in the phase
reports are wide.

## Dashboard screenshots

Real screenshots of the local dashboard on this project's data.

| Overview | Acoustic Timeline |
|---|---|
| ![Overview](docs/images/dashboard_overview.jpg) | ![Acoustic Timeline](docs/images/dashboard_timeline.jpg) |
| **Event Explorer** | **Anomaly Detection** |
| ![Event Explorer](docs/images/dashboard_event_explorer.jpg) | ![Anomaly Detection](docs/images/dashboard_anomaly.jpg) |

![Explainable AI](docs/images/dashboard_xai.jpg)

## Installation

Full local installation (Windows 11, Python 3.11). Two environments, because Perch needs TensorFlow and the
rest of the project uses PyTorch:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements/torch.txt -r requirements/dashboard.txt
.venv\Scripts\python -m pip install -e . --no-deps

python -m venv .venv-tf
.venv-tf\Scripts\python -m pip install -r requirements/perch-tf.txt
.venv-tf\Scripts\python -m pip install -e . --no-deps
```

Then fetch the model checkpoints and the dataset (not stored in git):

```powershell
.venv\Scripts\python scripts/models_download.py
.venv\Scripts\python scripts/models_verify.py
.venv\Scripts\python scripts/dataset_acquire.py
.venv\Scripts\python scripts/dataset_prepare.py
```

Details and exact versions: [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md), `requirements/lock-windows-py311.txt`.
Disk: about 2 GB of data, about 1.1 GB of checkpoints, about 7 GB of environments.

## Run locally

```powershell
.venv\Scripts\python -m streamlit run src/oceansentinel/dashboard/app.py
```

Open http://localhost:8501. With only a clone of this repository (no checkpoints, no full dataset) every page
still works on the published precomputed outputs; uploads and on-demand explanations then report that they
need the full installation.

**Analyse an uploaded recording (full installation):**
1. Recordings → *Analyse an uploaded file*.
2. Choose a WAV/FLAC/OGG/AIFF file (at least 16 kHz, 5 s to 3 h, up to 200 MB) and a channel rule.
3. Click **Run analysis**. Perch runs at about 11 windows/s on CPU (about 4 minutes for a 47-minute file).
4. Uploads are stored in `outputs/dashboard_uploads/`, never in `data/`, and can be deleted from the page.

**Reading the outputs:**
* **p(SRKW):** a temperature-scaled model score, not a guarantee.
* **Event score:** mean p × share of positive windows; a ranking, not a probability.
* **Potentially unfamiliar:** far from the classifier's training data.
* **Anomalous:** far from the training *background*. It may be vessels, recording-chain differences, other
  biology or artefacts; it is never a species label.
* **Highlighted XAI cells:** where removing audio changes the score; not biological cause.

**Tests:**

```powershell
.venv\Scripts\python -m pytest
.venv-tf\Scripts\python -m pytest tests/test_embeddings_phase3.py tests/test_phase6.py tests/test_phase7.py tests/test_phase8.py
```

## Cloud demo

**Live demo: https://oceansentinel.streamlit.app** (precomputed-results mode; verified on 2026-12-03, see
[`docs/GITHUB_AND_CLOUD_DEPLOYMENT_REPORT.md`](docs/GITHUB_AND_CLOUD_DEPLOYMENT_REPORT.md)). Deployment settings:

| Setting | Value |
|---|---|
| Main file | `deploy/streamlit_app.py` (thin wrapper that runs `src/oceansentinel/dashboard/app.py`) |
| Dependencies | `deploy/requirements.txt` (identical to `requirements-cloud.txt`; no TensorFlow or PyTorch) |
| Python | 3.11 |

**Available in the cloud demo:** all eight pages on the published held-out predictions (59 recordings), the
timeline, events, anomaly neighbours, the 74 saved Phase 8 explanation windows, analytics and CSV/PDF reports. Audio playback
and spectrograms work for the six published demo clips.

**Not available in the cloud demo:** new-upload analysis and on-demand explanations. They need Perch
(TensorFlow plus a 407 MB checkpoint), which is not in the repository. The app says so on the relevant pages
instead of producing any substitute prediction. Use the full local installation for these features.

## Limitations

Full list: [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md).
* One deployed classifier, SRKW vs not-SRKW; "not-SRKW" is a mixture, not a species.
* Single site, two SRKW recording days; thresholds do not transfer across days (anomaly background flag rate
  2.6 % on validation vs 12 % on test).
* Humpback calls are often scored as SRKW; the open-set rule rejects most of them.
* Event boundaries are about ±2 s (5 s windows); single calls are not resolved.
* Event and anomaly scores are rankings, not calibrated probabilities.
* On-demand XAI takes about 20 s per window on CPU; uploads use one channel rule; lossy formats shift
  predictions; AST is not used for uploads.
* No live monitoring.

## Future work

* Humpback hard negatives from more days.
* Multi-site annotated data and leave-one-site-out evaluation.
* Finer temporal resolution inside detected events.
* Per-deployment threshold recalibration.
* A resident Perch worker for streaming.

## Repository structure

```
configs/          YAML settings per phase (datasets, preprocess, models, training, openset, events, anomaly, xai)
src/oceansentinel/
  data/ preprocess/ embed/ train/ openset/ events/ anomaly/ xai/ dashboard/ utils/
deploy/           Streamlit Community Cloud entrypoint and pinned cloud requirements
scripts/          phase runners, dashboard_tf_worker.py, phase10_audit.py, storage_report.py
tests/            pytest suite (unit, integration, dashboard, release and deployment checks)
docs/             phase reports 0-10, architecture, methodology, limitations, presentation, demo guide
docs/images/      dashboard screenshots
data/manifests/   recordings, annotations, splits, licences, checksums
data/processed/   preprocessing summary and window manifests
data/embeddings/  Perch train embeddings and inference embeddings for the scored windows
data/raw/         six demo clips only (full dataset: scripts/dataset_acquire.py)
outputs/          frozen models, Phase 6-8 predictions, events, explanations, phase reports
```

Not in git: virtual environments, model checkpoints, the full raw audio, other embedding stores, logs and
dashboard runtime folders. See [`docs/DEPLOYMENT_REPOSITORY_AUDIT.md`](docs/DEPLOYMENT_REPOSITORY_AUDIT.md).

## References and credits

* **Data:** Orcasound (Pod.Cast annotations, humpback, vessel and sperm-whale recordings), CC BY-NC-SA 4.0;
  MBARI Pacific Sound, CC BY 4.0.
* **Models:** Google Perch 2.0 (Kaggle `google/bird-vocalization-classifier`, Apache-2.0); PANNs CNN14
  (Kong et al. 2020, Zenodo 3987831); AST (Gong et al. 2021, `MIT/ast-finetuned-audioset-10-10-0.4593`).
* **Methods:** Ghani et al. 2023 (bird-song embeddings for transfer learning); Guo et al. 2017 (temperature
  scaling); Sun et al. 2022 (nearest-neighbour OOD detection); Zhou et al. 2016 (CAM); Zeiler and Fergus 2014
  (occlusion); Sundararajan et al. 2017 (Integrated Gradients); Adebayo et al. 2018 (sanity checks).
  Full list: [`docs/FINAL_PROJECT_REPORT.md`](docs/FINAL_PROJECT_REPORT.md#22-references).
* **Code licence:** no licence file has been added yet, so default copyright applies to the code. The
  recordings keep their own licences above.
