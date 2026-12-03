# Phase 9 Report: Interactive Dashboard, Application Integration, Testing and Optimisation

Date: 2026-12-02. Status: **complete** (with the limitations in section 11). Phase 10 not started.

## 1. Summary

A Streamlit application (8 pages) that connects the frozen Phase 1-8 outputs into one interface:
* recordings with metadata, QC, audio, spectrograms and annotations;
* an interactive acoustic timeline;
* an event explorer;
* anomaly ranking with live nearest-neighbour lookup;
* saved and on-demand explanations;
* analytics, including the measured metrics of each phase;
* CSV and PDF exports.

New uploads are analysed with the same frozen pipeline: Perch runs in the TensorFlow environment through a
small worker process, the rest in the dashboard environment. Nothing was retrained, no checkpoint, embedding,
label or split was changed, and earlier results were not modified.

## 2. Files created

| File | Purpose |
|---|---|
| `src/oceansentinel/dashboard/app.py` | entry point, navigation |
| `src/oceansentinel/dashboard/paths.py` | project-root resolution and the registry of every artefact read (no machine paths) |
| `src/oceansentinel/dashboard/data.py` | adapters: recordings, annotations, window predictions + anomaly scores, unified events, ground-truth overlap, metrics, Phase 8 examples; schema checks; `DataUnavailable` errors |
| `src/oceansentinel/dashboard/audio.py` | segment reads (seek; Phase 2 channel rule), display log-mel, WAV bytes, upload validation |
| `src/oceansentinel/dashboard/services.py` | `TFBridge` (TensorFlow worker, cached on-demand occlusion), `FrozenPipeline` (frozen head, open-set policy, segmentation, anomaly), upload storage and cleanup |
| `src/oceansentinel/dashboard/reports.py` | CSV export and PDF (matplotlib PdfPages; no new dependency) |
| `src/oceansentinel/dashboard/ui.py` | design system (colours, CSS, Plotly template, cards, notes) |
| `src/oceansentinel/dashboard/charts.py` | spectrogram, waveform, timeline, cell-map figures |
| `src/oceansentinel/dashboard/state.py` | Streamlit caching of loaders and heavy objects |
| `src/oceansentinel/dashboard/views/{overview,recordings,timeline,events,anomaly,xai,analytics,reports}.py` | the 8 pages |
| `scripts/dashboard_tf_worker.py` | TensorFlow-side worker: `embed` (uploads) and `occlusion` (on-demand local-mean explanation) |
| `.streamlit/config.toml` | dark theme, upload limit 200 MB, minimal toolbar |
| `requirements/dashboard.txt` | streamlit 1.52.2, plotly 6.5.0, pandas 2.3.3 |
| `tests/test_phase9_dashboard.py` | 26 tests |

**Modified:** `README.md` (launch instructions).
**Environment:** `.venv` gained streamlit, plotly and pandas plus their dependencies. pip downgraded pillow
13.0 to 12.3 as a streamlit constraint; the full suite still passes.
**Not modified:** any earlier phase report, model or output. The folder `src/oceansentinel/dashboard/pages`
was renamed `views` before release, because Streamlit auto-registers a folder named `pages`.

## 3. Integration map

| Need | Source used | Adapter |
|---|---|---|
| Recording metadata, licence, site, date | `data/manifests/recordings.csv` | `data.load_recordings` |
| QC (RMS, peak, clipping, silence, dropouts, channel rule) | `data/processed/recordings_preprocessed.csv` (Phase 2) | merged in `load_recordings` |
| Annotations (verified / uncertain / recording-level weak) | `data/manifests/annotations.csv` | `load_annotations` (`kind` column keeps the three apart) |
| Window predictions (p(SRKW) temperature-scaled, unfamiliarity, state) | `outputs/phase6/window_predictions/{val,test,unknown_eval,unlabeled}.csv.gz` | `load_windows` |
| Window anomaly scores | `outputs/phase7/window_scores/perch_infer_*.npy`, aligned by `data/embeddings/infer/perch/*.h5` window ids | `load_windows` (one-to-one merge validated) |
| SRKW events, unfamiliar segments | `outputs/phase6/events/*` | `load_events` |
| Anomaly events | `outputs/phase7/events/anomaly_events_{dev,test}.csv` | `load_events` |
| Metrics | Phase 4B/5/6/7/8 result JSONs | `load_metrics` (copied, never recomputed) |
| Saved explanations | `outputs/phase8/{examples.json, attributions/, attributions_localmean/, explanations/}`, `phase8_results.json` | `load_xai_examples`, `load_xai_arrays` |
| Nearest reference windows | `data/embeddings/perch/train.h5` + Phase 7 frozen config | rebuilt `KNNAnomaly` (Phase 7 class), `xai.explain.knn_neighbours` (Phase 8) |
| New audio → predictions | Perch SavedModel (TF env) + frozen joblib head/policy + frozen Phase 6/7 configs | `dashboard_tf_worker.py embed` → `FrozenPipeline` (reuses `FrozenPredictor`, `segment_recording`, `unfamiliar_segments`, `anomaly_events`) |
| On-demand explanation | Phase 8 `PerchRunner`, `LinearHead`, `STFTMasker` (local-mean fill from `configs/xai.yaml: primary_fill`) | `dashboard_tf_worker.py occlusion`, cached in `outputs/dashboard_cache/xai/` |

**Models available.**
* Perch 2.0 + Phase 4B head (deployed; all functions).
* AST: Phase 8 IG results exist, but AST is not wired for new inference, so the dashboard does not present AST
  as equivalent.
* No humpback or vessel *detector* is deployed. The dashboard's categories are those the project actually
  produces: SRKW event (model), potentially unfamiliar, anomalous activity, and verified annotations.

## 4. Architecture decisions

* **Two environments.** Perch needs TensorFlow (`.venv-tf`); the dashboard runs in `.venv`. The bridge calls
  a worker by subprocess with a timeout. Results come back as `.npz` files, and errors are shown to the user
  verbatim.
* **Read-only by default.** Saved outputs are displayed, not recomputed. The only computations are display
  spectrograms, nearest-neighbour lookup for one selected window, uploads, and on-demand occlusion.
* **Memory.** Audio is read by seek for the requested span only (≤ 120 s). The 47-minute humpback file never
  loads whole. Embeddings for a neighbour query are read one row at a time from HDF5. Caches are bounded:
  segments 16 entries, XAI arrays 32, on-demand occlusion files 200.
* **Integrity.** Labelled, unlabelled, predicted and annotated information use separate colours and labels.
  Event score is labelled as a model score, not a probability of correctness. Anomaly pages state that a
  distance is not a species. Exploratory recordings are flagged. Training recordings show no "predictions",
  because the models were fitted on them.
* **Uploads** go to `outputs/dashboard_uploads/<sha256-prefix>/`. File names are sanitised. "Delete all
  dashboard uploads" removes only that folder, guarded against paths under `data/` (tested).

## 5. Dashboard features

| Page | What it shows (all from real outputs) |
|---|---|
| Overview | 113 recordings / 8.44 h; 59 scored recordings (15,155 windows); 112 SRKW events; 6,169 unfamiliar windows (760 segments); 8,290 anomalous windows (469 events); activity per recording; window-state distribution; SRKW event table; system/model status |
| Recordings | searchable, filterable table; metadata and QC cards; waveform, log-mel spectrogram with annotation bars; audio player; annotations; existing outputs. Upload tab: validation, analysis, timeline and events of the upload, cleanup |
| Acoustic Timeline | Plotly: p(SRKW), unfamiliarity and anomaly score with thresholds, plus interval tracks (verified annotations, SRKW events, unfamiliar segments, anomaly events); type, score, anomaly and time-range filters; range slider and zoom; event table, selection opens the Event Explorer |
| Event Explorer | class, interval (refined and raw), event score, unknown state, anomaly, annotation overlap; audio with context; spectrogram with boundaries; per-window state strip; Phase 8 boundary explanation (what stopped the start and end, diagnosis) |
| Anomaly Detection | method, baseline, threshold, frozen config; score distributions; flag rate per recording; ranking (events or windows); query audio and spectrogram; live 20-NN table (distance, recording, label status, recording chain, day, site; 20th distance equals the stored score); chain warning; neighbour audio |
| Explainable AI | 74 saved windows: Perch spectrogram with the top 12.5 % local-mean cells, the local-mean occlusion map, Perch-CAM, and the superseded noise-floor map (labelled); on-demand local-mean occlusion for any 5 s window (spinner, cache); deletion curves (0-25 %), insertion curves (flagged), randomisation, stability and sanity table; band profiles |
| Analytics | states and p(SRKW) by source; events by split and recording date; QC; measured metrics by phase with validation and test kept apart |
| Reports | filters (recordings, types, score, time range) → CSV (`event_id, recording_id, source_dataset, split, start/end/duration seconds, event_type, predicted_class, confidence, p_srkw_mean, unknown_state, anomaly_score, detection_method, ground_truth_label, annotation_available, recording_level_label`); PDF with identification, configuration, recordings, events table, distributions, up to 3 spectrograms, up to 2 explanation panels, limitations, software |

**Dataset figures.** The manifest holds 113 recordings totalling **8.44 h** (computed from
`duration_seconds`), not the 9.6 h quoted in the brief. Data on disk is 1.94 GB, matching the brief.

## 6. Existing components reused

* `events.predictions.FrozenPredictor`
* `openset.policy.RejectionPolicy` (inside the predictor)
* `events.segmentation.segment_recording`, `unfamiliar_segments`, `flag_overlaps`
* `anomaly.detectors.KNNAnomaly`, `anomaly.baseline.reference_mask` / `condition_of`
* `anomaly.temporal.anomaly_events`
* `xai.perch.{PerchRunner, LinearHead}`, `xai.regions.{Grid, STFTMasker}`, `xai.faithfulness.order_from_map` /
  `random_orders`, `xai.explain.knn_neighbours`
* `embed.extract._segments`, `channel_stats_from_phase2`
* `embed.models.PerchEmbedder`, `preprocess.adapters.get_adapter`, `preprocess.channels.apply`
* `data.windows.window_starts`, `data.audio_io.{SUPPORTED_EXTENSIONS, resample}`
* `train.data.load_dev`, `utils.config.load_config`

## 7. Testing

**Unit and integration** (`tests/test_phase9_dashboard.py`, 26 tests, all executed and passing):
* manifest metadata equals the CSV, and annotation counts match;
* window predictions equal the Phase 6 CSVs and anomaly scores equal the Phase 7 arrays, aligned by window id;
* SRKW, unfamiliar and anomaly event counts and timestamps equal the source files;
* metrics are copied exactly (Phase 6 test F1; Phase 8 0.019 and 0.74);
* the Phase 8 example deletion value matches the audit JSON;
* event filtering rules (confidence only constrains SRKW events; NaN handling; time range; empty table);
* ground-truth attachment uses only verified annotations ("?" regions and weak labels kept apart);
* missing files, invalid JSON and missing columns give readable errors;
* audio: segment length, channel rules, end clipping, invalid ranges, the 120 s limit, missing file;
* log-mel frequency alignment (3 kHz tone in the right band); WAV playback bytes, including 250 kHz
  downsampling and silence;
* upload validation: valid file, unsupported type, empty, corrupted, too short, under 16 kHz, digital
  silence, NaN samples;
* CSV export holds exactly the filtered records; PDF is valid, including an empty selection;
* uploads stay isolated and cleanup leaves `data/` intact; cache pruning;
* missing TensorFlow environment or checkpoints are reported;
* recordings without events or with unknowns; the longest recording (47 min);
* **end to end:** the real Perch worker on a validation recording reproduces the stored Phase 6 predictions
  (max |Δp| 0.007, identical states, same 58 windows);
* **headless render of all 8 pages** (Streamlit `AppTest`): no exceptions, no errors.

**Regression.** Full suite in `.venv`: **346 passed, 2 skipped, 0 failed**. The skips are the TF-only Perch
test in the torch env and symlinks on Windows.

**Live check.** The app was launched with `streamlit run` on port 8501 and every page was opened in the
built-in browser at 1440 × 900. Checked interactively:
* row selection on Recordings, audio and spectrogram;
* timeline filters and event selection → Event Explorer link;
* anomaly event selection → neighbour table (20th distance 81.60 equal to the stored 81.60);
* XAI saved windows and evaluation tab;
* **on-demand occlusion** (20.3 s; p 0.884; deleting the top 12.5 % gives 0.003, random 0.890);
* Analytics metric tabs;
* PDF build (10 pages, 1.45 MB, opened and viewed).

**Fixes after inspection:**
* the auto-registered `pages/` folder (renamed);
* a Python 3.11 f-string syntax error;
* overlapping legends;
* card overflow for long values;
* "nan" QC text;
* mixed Phase 4B/5 metric table;
* low-contrast spectrograms in PDF and app;
* recording-list wrapping in the PDF;
* open `.npz` handles locking files on Windows;
* the deprecated `use_container_width`;
* a missing insertion-curve view.

The upload *widget* itself was not driven in the browser: the browser tool cannot attach files. The upload
path is covered by the validation tests and the end-to-end worker test.

## 8. Runtime performance (this laptop)

| Step | Time |
|---|---|
| First data load (manifest + 15,155 windows + 1,341 events) | about 1.7 s |
| Page render after loading (headless) | Overview 2.1 s (cold); Recordings 0.8 s; others 0.1-0.5 s |
| Anomaly neighbour lookup | reference fit about 2 s once (cached); query < 0.1 s |
| On-demand occlusion | about 20 s per 5 s window on CPU (cached afterwards) |
| Upload analysis | about 14 s for a 61 s recording (Perch about 7.5 s + process start) |
| PDF build | about 10-20 s (spectrograms read from audio) |

## 9. Storage

| | Before Phase 9 | After Phase 9 |
|---|---|---|
| Project data (datasets, metadata, embeddings, checkpoints, outputs, other) | 3.16 GB | 3.16 GB (+2 MB outputs) |
| Environments (`.venv`, `.venv-tf`) | 6.59 GB | 6.90 GB (+0.31 GB: streamlit, plotly, pandas, pyarrow ...) |
| Project total incl. environments | 9.76 GB | 10.07 GB |
| Dashboard folders | - | cache 0.4 MB, exports 1.4 MB, uploads 0 |

* The 8 GB target, which `scripts/storage_report.py` applies to project data, is met (3.16 GB).
* **Counting the Python environments, the folder is now 10.07 GB, just above the 10 GB operational limit.**
  Most of that is `.venv` (5.2 GB, mainly PyTorch/CUDA) and `.venv-tf` (about 2 GB).
* Nothing was deleted. Candidates the owner could review (not done automatically): the pip cache (outside
  the project) and the PANNs embeddings and checkpoint (reference only; 2 GB and below).

## 10. How to launch and use

```powershell
cd <path-to>\oceansentinel
.venv\Scripts\python -m streamlit run src/oceansentinel/dashboard/app.py
```

Open http://localhost:8501. Requirements:
* `.venv` with `requirements/dashboard.txt` installed;
* `.venv-tf` (Perch) for uploads and on-demand explanations. All other pages work without it, and the
  Overview shows its status.

**Using the pages:**
* **Recordings:** select a row, then pick an excerpt to listen to and view.
* **Analyse an uploaded file:** upload, check the validation result, then run the analysis.
* **Acoustic Timeline:** pick a recording, filter, zoom, and select an event to open it.
* **Event Explorer:** audio, spectrogram with boundaries, and why the boundaries fall where they do.
* **Anomaly Detection:** select a ranked anomaly to see its nearest reference windows.
* **Explainable AI:** browse saved windows, or compute an explanation for any 5 s window (about 20 s).
* **Reports:** filter, then download the CSV or build and download the PDF (also saved to
  `outputs/dashboard_exports/`).

## 11. Known limitations

* Predictions exist only for held-out recordings (59 of 113). Training recordings are not scored on purpose.
* The deployed classifier is SRKW vs not-SRKW. There is no humpback or vessel detector, so the timeline cannot
  show those as predicted classes; annotations show them where they are verified.
* Event score is not calibrated. Anomaly thresholds do not transfer across days (Phase 7). Single-site data:
  no cross-site claims.
* On-demand explanations cost about 20 s per window on CPU. Batch explanation of a whole recording is
  deliberately not offered.
* Uploads use one channel rule for the whole file (chosen by the user; default mean), not the per-recording
  Phase 2 analysis.
* The AST challenger is not available for new inference in the dashboard.
* Storage including environments is 10.07 GB (section 9).

## 12. Unimplemented features

* Batch or recording-wide on-demand XAI (not done: cost, and the brief asks for on-demand only).
* Real-time monitoring (out of scope: the project analyses archived recordings).
* AST inference for uploads (not wired; Perch is the deployed backbone).
