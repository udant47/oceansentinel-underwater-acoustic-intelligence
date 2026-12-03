# OceanSentinel architecture

## Repository layout

```
oceansentinel/
  configs/              default.yaml (all settings) + backbones/{perch,panns_cnn14,ast}.yaml
  src/oceansentinel/    installable package (src layout)
    utils/              config, paths, logging, seed, storage, hardware, tracking
    data/               audio I/O, validation, metadata, synthetic audio   (no ML code)
    preprocess/         backbone input specs, resample/normalise/window     (no ML code)
    embed/              HDF5 embedding store (+ extractors in Phase 2)
    models/  train/     classifier heads / training loops                   (Phase 2+)
    events/  anomaly/   temporal events / unknown + anomaly detection       (Phase 3+)
    xai/     eval/      explainability / metrics + reports                  (Phase 4+)
    dashboard/          UI; reads saved artifacts only                      (Phase 5)
  scripts/              thin CLIs: hardware_audit, storage_report, validate_config,
                        generate_synthetic, smoke_test
  notebooks/            remote_runner.ipynb (Kaggle/Colab; calls scripts only)
  tests/                pytest suite, synthetic fixtures only, isolated temp project root
  requirements/         base, dev, torch, perch-tf, lock-windows-py311
  docs/                 this file, ENVIRONMENT.md, PHASE0_REPORT.md
  data/ embeddings/ checkpoints/ cache/ outputs/   generated, git-ignored, storage-monitored
```

Deviations from the proposed structure, and why:

* **`src/oceansentinel/...` instead of `src/data/...`.** Importing a package literally named `src`
  is fragile (name clashes, breaks when installed). A named package installed in editable mode
  works identically locally, in tests, and on Kaggle/Colab.
* **`train/` split out of `models/`.** The brief requires training separated from evaluation;
  keeping model definitions, training loops and evaluation in three packages makes the
  dependency direction explicit: `eval` never imports `train`, `dashboard` never imports `models`.
* **Data folders at the root, not under `outputs/`.** Each storage category has its own top-level
  folder so the storage monitor can measure them separately and `.gitignore` stays simple.

Dependency direction: `utils` <- `data` <- `preprocess` <- `embed` <- `models`/`train` <- `events`/`anomaly`/`xai` <- `eval` <- `dashboard` (dashboard reads files, not objects).

## Backbone investigation (desk research, to be verified experimentally)

These values come from the published papers and model cards as I know them; none of the
models were downloaded in Phase 0. Every row marked *verify* is checked in Phase 1/2 before use.

| | Perch | PANNs CNN14 | AST |
|---|---|---|---|
| Training data | Bird song (Xeno-canto); v2 adds wider taxa | AudioSet (527 general classes) | AudioSet (ImageNet-initialised ViT) |
| Framework | TensorFlow (SavedModel / Kaggle Models) | PyTorch | PyTorch (Hugging Face `transformers`) |
| Input | 32 kHz waveform, 5 s windows | 32 kHz waveform, 64-bin log-mel inside model (50 Hz-14 kHz) | 16 kHz, 128-bin Kaldi fbank, 10.24 s |
| Embedding | 1280-d (v1; v2 *verify*) | 2048-d | 768-d |
| Size | ~80 MB (*verify*) | ~80 M params, ~320 MB checkpoint | ~87 M params, ~350 MB |
| Licence | Apache-2.0 | Code MIT; weights (Zenodo) *verify* | Code BSD-3-Clause; HF weights *verify* |
| Local GPU | No (TF has no native-Windows GPU after 2.10) | Yes, RTX 4050 | Yes, inference fp16; fine-tuning tight on 6 GB |

Underwater-specific concerns that the experiments must address:

1. **Frequency coverage.** Fin/blue whale calls sit at 10-40 Hz, below PANNs' 50 Hz mel floor and
   near the bottom of Perch's range; odontocete clicks and whistles extend above 16 kHz, beyond
   AST's 8 kHz Nyquist. Options to test: bandwidth-aware class selection, or playback-speed
   transposition (treat a recording as if sampled at k x its rate) before embedding.
2. **Domain shift.** None of the three were trained on hydrophone data. Perch has published
   evidence of transfer to non-bird bioacoustics; AudioSet models include some "ocean/whale/boat"
   sounds. Which transfers best is an experimental question, not an assumption.
3. **Window length.** Event durations range from ms clicks to multi-second songs; window and hop
   are per-backbone config values, so they can be swept.

## Framework-neutral embedding contract

Perch (TF) and PANNs/AST (PyTorch) run in separate environments. They meet only through the
HDF5 store in `oceansentinel.embed.store` (one file per backbone x dataset):
`embeddings (N, D) float16 gzip`, `recording_id`, `start_s`, `end_s`, plus attrs (backbone,
sample rate, window, hop, schema version). Everything downstream (classifiers, events, anomaly,
XAI, dashboard) reads only this format, so it never needs TensorFlow.

float16 halves storage; Phase 2 must confirm classifier metrics are unchanged versus float32.
Estimate: 100 h of audio, 2.5 s hop -> 144 k windows; x 2048-d x 2 bytes ~ 0.6 GB for PANNs
before compression, ~0.2-0.4 GB for Perch/AST.

## Experiment tracking

Chosen: a **local JSON tracker** (`utils/tracking.py`), with optional MLflow mirroring.

* W&B needs an account and network; it fails the "works offline" requirement as a primary.
* MLflow is solid but adds ~100+ MB of dependencies and a server/UI for a 14-day solo project.
* The local tracker records name, full merged config, seed, git commit (with `-dirty`), params,
  step metrics (`metrics.jsonl`), final metrics, artifacts with sizes, duration and status,
  written atomically. `list_runs()` feeds model-comparison tables. Setting
  `tracking.backend: mlflow` mirrors to MLflow if installed; failures fall back silently to local
  (logged as a warning, never lost).
