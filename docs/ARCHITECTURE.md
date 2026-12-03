# OceanSentinel architecture (as implemented, Phase 10)

This replaces the Phase 0 design note. The original text, including the backbone desk research and the
tracking decision, is kept verbatim in `outputs/reports/phase10/ARCHITECTURE_phase0_original.md` and in the
appendix below.

## 1. System overview

```mermaid
flowchart LR
  subgraph DATA["data/ (read-only)"]
    RAW[raw audio<br/>Orcasound + MBARI]
    MAN[manifests<br/>recordings, annotations, splits]
    WIN[window manifests<br/>5 s / 2.5 s and 1 s hop]
    H5[(HDF5 embeddings<br/>Perch, AST, PANNs)]
  end
  subgraph TF[".venv-tf (TensorFlow 2.22, CPU)"]
    PERCH[Perch 2.0 SavedModel<br/>1536-d embedding<br/>16x4 spatial grid]
    WORKER[scripts/dashboard_tf_worker.py<br/>embed / occlusion]
  end
  subgraph PT[".venv (PyTorch, sklearn, Streamlit)"]
    PRE[preprocess<br/>channel rule, resample, QC]
    HEAD[SRKW head<br/>StandardScaler + L2 LR, T=1.60]
    OS[open-set policy<br/>kNN-1 cosine >= 0.640<br/>low-conf 0.5 +/- 0.22]
    SEG[event segmentation<br/>runs >= 3 positives, 2 s shrink]
    AN[anomaly kNN-20<br/>extended background]
    XAI[XAI: Perch-CAM, local-mean occlusion]
    DASH[Streamlit dashboard<br/>8 pages, CSV/PDF]
  end
  RAW --> PRE --> WIN --> PERCH --> H5
  H5 --> HEAD --> OS --> SEG
  H5 --> AN
  H5 --> XAI
  SEG --> DASH
  AN --> DASH
  XAI --> DASH
  MAN --> DASH
  DASH -- "upload / explain (subprocess, .npz)" --> WORKER --> PERCH
```

## 2. Components and code

| Stage | Code | Configuration | Outputs |
|---|---|---|---|
| Acquisition, manifest, splits | `src/oceansentinel/data/` (`download`, `manifest`, `splits`, `leakage`, `duplicates`, `annotations`) | `configs/datasets.yaml` | `data/raw/`, `data/manifests/` |
| Preprocessing | `preprocess/channels.py` (first / mean / energy_select), `qc.py`, `normalize.py` (perch-hoplite), `adapters.py` (per-backbone input), `windowing.py` | `configs/preprocess.yaml` | `data/processed/` |
| Embeddings | `embed/extract.py` (segment-wise decode, resample once, batch, validate), `embed/models.py` (Perch, AST, PANNs), `embed/store.py` (HDF5) | `configs/models.yaml` | `data/embeddings/<backbone>/<split>.h5`, `data/embeddings/infer/perch/` |
| Classification | `train/` (eligibility lp1.0, baselines, optimisation, calibration) | `configs/training.yaml`, `configs/phase4b.yaml` | `outputs/models/phase4b/perch_srkw_selected.joblib` |
| Open set | `openset/scores.py`, `openset/policy.py` | `configs/openset.yaml` | `outputs/models/phase5/openset_policy.joblib` |
| Events | `events/predictions.py` (`FrozenPredictor`), `segmentation.py`, `matching.py` | `configs/events.yaml` + frozen JSON (sha256) | `outputs/phase6/` |
| Anomaly | `anomaly/{detectors,baseline,evaluation,temporal,synthetic}.py` | `configs/anomaly.yaml` + frozen JSON (sha256) | `outputs/phase7/` |
| XAI | `xai/{perch,regions,faithfulness,explain,ast_ig,acoustics}.py` | `configs/xai.yaml` (`primary_fill: local_mean`) | `outputs/phase8/` |
| Dashboard | `dashboard/{app,paths,data,audio,services,reports,ui,charts,state}.py`, `dashboard/views/*` | `.streamlit/config.toml` | `outputs/dashboard_{uploads,cache,exports}/` |

## 3. Two environments, one data contract

* Perch is a TensorFlow SavedModel (jax2tf-converted, CPU, no gradients). AST and PANNs, scikit-learn heads
  and the dashboard live in `.venv` (PyTorch).
* The environments share the framework-free package and exchange **files only**: HDF5 embedding stores
  (`embeddings` float16, `recording_id`, `start_s`, `end_s`, metadata columns, attributes) and, for the
  dashboard, `.npz` results.
* The dashboard calls `scripts/dashboard_tf_worker.py` with the `.venv-tf` interpreter by `subprocess`: a
  fixed argument list, a timeout, and a JSON summary on stdout.
  * `embed`: windows a file exactly like the Phase 6 inference extraction (5 s windows, 1 s hop, end-aligned
    last window, recording channel rule, polyphase resampling to 32 kHz, perch-hoplite normalisation, batch 32).
  * `occlusion`: the audited Phase 8 local-mean occlusion for one window.
* `FrozenPipeline` (`dashboard/services.py`) then applies, in `.venv`:
  * the Phase 4B head and temperature;
  * the Phase 5 policy (kNN reference rebuilt deterministically from the training Pod.Cast windows);
  * the Phase 7 kNN detector (reference rebuilt from `extended_background`);
  * the Phase 6 and Phase 7 frozen segmentation parameters.
* Phase 10 verified that this path reproduces stored predictions for 6 recordings: identical windows and
  events, |Δp| ≤ 0.024 except at decision boundaries; stored embeddings are float16.

## 4. Data flow per window

```mermaid
flowchart TB
  A[audio file] -->|seek segment, channel rule| B[mono float32]
  B -->|resample to 32 kHz| C[5 s window 160000 samples]
  C -->|perch-hoplite: remove mean, peak to 0.25| D[Perch]
  D --> E[embedding 1536]
  E -->|StandardScaler . w + b, /T, sigmoid| F[p SRKW]
  E -->|cosine kNN-1 to 1478 train Pod.Cast windows| G[unfamiliarity]
  F & G -->|rules: unf >= 0.640; abs p-0.5 <= 0.2225; p >= 0.5| H[state]
  E -->|standardised Euclidean 20th-NN to 2186 background windows| I[anomaly score]
  H -->|runs of known_positive >= 3, low-conf edges, 2 s shrink| J[SRKW events]
  H -->|runs of potentially_unfamiliar| K[unfamiliar segments]
  I -->|>= 53.16, runs >= 2| L[anomaly events]
```

## 5. Design rules that hold across the code

* **Test isolation:** `train.data.load_dev` raises `TestSetAccessError` for test unless `allow_test=True`.
  That flag appears only in the final-test stages of Phases 5 and 7 and in the Phase 10 audit (checked in
  `tests/test_phase10_release.py`).
* **Frozen configurations:** Phases 6 and 7 store their selected parameters with a SHA-256 hash, verified
  before every test run.
* **Labels are policy-driven:** `train/eligibility.py` (lp1.0). Negatives are task-specific, uncertain
  regions are never negatives, and weak labels are never window labels.
* **The dashboard reads; it does not train.** No dashboard path refits a model on new data.

---

## Appendix: Phase 0 design note (original text, preserved)

Phase 0 planned `models/`, `eval/` and `dashboard/` packages. In practice:
* model heads live in `train/`;
* evaluation lives in each phase's module (`events/matching.py`, `anomaly/evaluation.py`,
  `xai/faithfulness.py`);
* the dashboard reads saved files and, for uploads, uses the worker plus `FrozenPipeline`.

The Phase 0 backbone desk research was superseded by measured facts in Phase 3: Perch 2.0 embedding 1536-d
(not 1280), checkpoint 392 MB, outputs verified. The local JSON experiment tracker (`utils/tracking.py`) was
used throughout (`outputs/experiments/`). The full original text is in
`outputs/reports/phase10/ARCHITECTURE_phase0_original.md`.
