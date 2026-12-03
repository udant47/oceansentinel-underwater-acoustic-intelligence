# Phase 10A: Project Inventory

Date: 2026-12-03. Every status below is backed by a file and, where marked **[V]**, by a check executed in
Phase 10 (`scripts/phase10_audit.py`; evidence JSON in `outputs/reports/phase10/`).

Status codes:
* **V**: implemented and verified in Phase 10.
* **I**: implemented but not independently re-verified in Phase 10 (verified in its own phase).
* **P**: partially implemented.
* **N**: not implemented.
* **L**: known limitation.

## Repository facts

* Root: `README.md`, `pyproject.toml` (editable package `oceansentinel`), `requirements/` (base, dev, torch,
  perch-tf, dashboard, lock file), `configs/` (11 YAML files plus `backbones/`), `src/oceansentinel/`,
  `scripts/` (35 scripts), `tests/` (17 test modules), `docs/` (phase reports 0-9, protocols).
* Data: `data/raw`, `data/manifests`, `data/processed`, `data/embeddings`. Outputs: `outputs/`. Checkpoints:
  `checkpoints/`.
* Environments: `.venv` (PyTorch, analysis, dashboard) and `.venv-tf` (TensorFlow 2.22, Perch).
* **Git:** the folder is a git repository with **no commits**; every file is untracked (`git status`). Nothing
  is version-controlled yet.

## Inventory

| Component | What exists (paths) | Evidence | Status |
|---|---|---|---|
| **Data: recordings** | `data/raw/{orcasound_podcast, orcasound_humpback, orcasound_vessels, orcasound_sperm_whale, mbari_pacific_sound}`; `data/manifests/recordings.csv` (113 rows) | all 113 files exist and are readable; sample rate, channels, duration and size match the manifest; sha256 of all 113 files matches | V |
| Data: annotations | `data/manifests/annotations.csv` (2,611 rows: 2,466 verified events, 118 uncertain/excluded, 27 recording-level weak labels) | all reference valid recordings; 0 invalid or out-of-range intervals | V |
| Data: licences | manifest `license` column; `docs/datasets/SOURCES.md` | Orcasound (105 recordings) CC BY-NC-SA 4.0; MBARI (8) CC BY 4.0 | V |
| Splits | `data/manifests/splits.csv`, `recording_id → group_id → split`; `src/oceansentinel/data/splits.py`, `leakage.py` | 0 groups in more than one split; splits.csv agrees with the manifest; windows and embeddings keep the recording's split | V |
| Preprocessing | `src/oceansentinel/preprocess/{channels,qc,normalize,adapters,windowing,pipeline}.py`; `data/processed/recordings_preprocessed.csv`; `configs/preprocess.yaml` | channel rule per recording (first / mean / energy_select), polyphase resampling, QC; re-used unchanged by the Phase 10 end-to-end runs, which reproduced stored predictions | V (via 10C) |
| Windowing | `data/processed/windows/{train_5s, infer_5s, train_ast, infer_ast}.csv.gz` | 77,420 window rows, 0 split mismatches | V |
| Embeddings: Perch | `data/embeddings/perch/*.h5` (train_5s), `data/embeddings/infer/perch/*.h5` (1 s hop, non-train splits) | dims 1536; no duplicate window ids; split-consistent; recomputed from raw audio in 10C to < 0.025 in p | V |
| Embeddings: PANNs, AST | `data/embeddings/{panns_cnn14,ast}/*.h5` | stores intact and split-consistent; used only for benchmarks (Phases 3-5, 8) | I |
| Models: Perch backbone | `checkpoints/perch/perch_v2_cpu` (SavedModel, 410 MB) | runs in `.venv-tf`; no gradients (jax2tf) | V |
| Models: SRKW head | `outputs/models/phase4b/perch_srkw_selected.joblib` (StandardScaler + L2 LR) + T = 1.6015 (`outputs/models/phase5/openset_policy.joblib`) | val and test metrics recomputed exactly (10D) | V |
| Models: challengers | `checkpoints/{ast, panns_cnn14}`; `outputs/models/phase4a/*`, `phase4b/ast_srkw_selected.joblib` | benchmark only; not used for decisions | I |
| Open set | `src/oceansentinel/openset/{scores,policy}.py`; `configs/openset.yaml`; policy joblib (kNN-1 cosine ≥ 0.640, low-confidence 0.5 ± 0.2225) | test AUROC 0.955 and rates recomputed exactly; states recomputed for 8,534 windows in Phase 8 (0 mismatches) | V |
| Events | `src/oceansentinel/events/{segmentation,matching,predictions}.py`; `configs/events.yaml`; frozen config sha a5438ccc...; `outputs/phase6/` | event metrics (val and test, IoU 0.1/0.3/0.5) recomputed exactly; re-segmentation from new embeddings gives identical intervals (10C) | V |
| Anomaly | `src/oceansentinel/anomaly/*`; `configs/anomaly.yaml`; frozen config sha 846e5a23...; `outputs/phase7/` | val and test AUROCs and test background FPR recomputed exactly by re-fitting the frozen kNN | V |
| XAI | `src/oceansentinel/xai/*`; `configs/xai.yaml` (primary_fill local_mean); `outputs/phase8/` | audited medians recomputed exactly from stored arrays; Phase 8 audit recomputed one example from raw audio | V |
| Dashboard | `src/oceansentinel/dashboard/` (app, data, audio, services, reports, ui, charts, state, `views/` ×8); `scripts/dashboard_tf_worker.py`; `.streamlit/config.toml` | 8 pages render headless; live checks in Phase 9 and 10 | V (10E) |
| Reports export | `src/oceansentinel/dashboard/reports.py` | CSV/PDF tests; timed in 10F | V |
| Tests | `tests/` (17 modules) | full suite re-run in 10I | V |
| Documentation | `docs/PHASE0-9_REPORT.md`, `docs/{anomaly,openset}/PROTOCOL.md`, `docs/training/*`, `docs/datasets/*`, `docs/preprocessing/BACKBONE_SPEC.md`, `docs/ENVIRONMENT.md`, `docs/ARCHITECTURE.md` (Phase 0), README | updated in Phase 10 (10J-M) | V |
| Storage | `scripts/storage_report.py`; `outputs/reports/storage_report.json` | re-measured in 10G | V |
| Experiment logs | `outputs/experiments/` (tracking runs), `outputs/logs/` | present; not re-verified line by line | I |
| Live monitoring | n/a | archived and uploaded recordings only | N |
| Humpback / vessel detectors | Phase 4A probes exist as baselines (`perch_call_species`, `perch_vessel_recording`) | not deployed; the dashboard shows humpback and vessels only as annotations | N (deployed) / L |
| Cross-site validation | labelled data from one site (Orcasound Lab) | impossible with current labels | L |
| AST upload inference | AST embeddings and head exist | not wired into the dashboard | N |
| Version control | `.git` with no commits | nothing committed | P |

## Known limitations carried into every report

1. The deployed classifier is SRKW vs not-SRKW. "Not-SRKW" is a mixture (background, vessels, humpback, other
   sounds), not one species.
2. There is no deployed humpback or vessel detector.
3. Only held-out recordings are scored (59 of 113); training recordings are deliberately not scored.
4. Labelled data is single-site; there is no cross-site claim.
5. Anomaly ≠ species. Unfamiliarity (Phase 5, distance to SRKW-task training data) ≠ anomaly (Phase 7,
   distance to background).
6. Event scores are not calibrated probabilities. Anomaly thresholds do not transfer across days (test
   background FPR 0.12 vs 0.026 on validation).
7. AST is not used for upload inference. On-demand XAI takes about 20 s per window on CPU. Uploads use one
   selected channel rule. There is no real-time monitoring.
