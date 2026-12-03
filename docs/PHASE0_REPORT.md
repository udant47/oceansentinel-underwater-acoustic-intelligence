# OceanSentinel Phase 0 report

Date: 2026-11-30. Machine: MSI laptop, workspace `C:\Users\<user>\oceansentinel`.
Everything below was executed on that machine; numbers are copied from actual output.

## A. Architecture decisions

1. **Installable `src/oceansentinel` package** (src layout, editable install) instead of a bare
   `src/` import root. Same imports locally, in tests and on Kaggle/Colab.
2. **Module boundaries:** `data` and `preprocess` contain no ML code; `train` is separate from
   `models` and `eval`; `xai` is separate from classification; `dashboard` only reads saved files.
   Future-phase packages exist as documented empty packages, with no placeholder functions.
3. **Lean core environment now; PyTorch and TensorFlow stacks later and separately.** The two
   frameworks only meet through a framework-neutral HDF5 embedding store (float16, gzip, chunked,
   append-only), which is already implemented and tested.
4. **Per-backbone input specs** in config (Perch 32 kHz/5 s, PANNs 32 kHz, AST 16 kHz/10.24 s).
   Nothing assumes one sample rate.
5. **soundfile + scipy** for audio (small, cross-platform, streaming reads) rather than librosa.
6. **Local JSON experiment tracker** as source of truth, optional MLflow mirror. Works offline.
7. **Storage monitor with enforcement:** `check_can_write()` refuses writes that would exceed the
   10 GB limit or push the disk below 20 GB free; scripts call it before writing.
8. **Tests run in an isolated temp project root** (`OCEANSENTINEL_ROOT`), so the suite never
   touches real data folders.

## B. Files created

| Path | Purpose |
|---|---|
| `pyproject.toml`, `requirements.txt`, `requirements/{base,dev,torch,perch-tf}.txt` | Packaging and per-environment dependencies |
| `requirements/lock-windows-py311.txt` | Exact verified versions |
| `.gitignore`, `.vscode/settings.json` | Ignore data/envs/secrets; point VS Code at `.venv` and pytest |
| `configs/default.yaml` | Project, paths, storage, hardware, data, audio, embedding, training, evaluation, logging, tracking |
| `configs/backbones/{perch,panns_cnn14,ast}.yaml` | Backbone input specs |
| `src/oceansentinel/utils/config.py` | YAML load, deep merge, `--set` overrides, validation |
| `src/oceansentinel/utils/paths.py` | Project-root discovery, path resolution |
| `src/oceansentinel/utils/logging.py` | Console + JSON-lines structured logging |
| `src/oceansentinel/utils/seed.py` | Seeding for Python/NumPy/torch/TF |
| `src/oceansentinel/utils/storage.py` | Storage monitor, budget status, write guard |
| `src/oceansentinel/utils/hardware.py` | Hardware/environment audit |
| `src/oceansentinel/utils/tracking.py` | Local experiment tracker (+ optional MLflow) |
| `src/oceansentinel/data/audio_io.py` | Load (segments, streaming), metadata, resample, save |
| `src/oceansentinel/data/validation.py` | Quality checks with error/warning issue codes |
| `src/oceansentinel/data/synthetic.py` | Whale upsweeps, click trains, vessel noise, ambient, scenes with events |
| `src/oceansentinel/preprocess/base.py` | Backbone input spec, waveform preparation, windowing |
| `src/oceansentinel/embed/store.py` | HDF5 embedding store |
| `src/oceansentinel/{models,train,events,anomaly,xai,eval,dashboard}/__init__.py` | Documented package boundaries for later phases |
| `scripts/{hardware_audit,storage_report,validate_config,generate_synthetic,smoke_test}.py`, `scripts/_common.py` | CLIs |
| `notebooks/remote_runner.ipynb` | Thin Kaggle/Colab runner |
| `tests/{conftest,test_config,test_audio,test_synthetic_preprocess,test_infra,test_scripts}.py` | Test suite |
| `README.md`, `docs/{ARCHITECTURE,ENVIRONMENT,PHASE0_REPORT}.md` | Documentation |

No existing files were modified: the workspace folder was empty. A local git repo was initialised
(no commits, no remote, nothing pushed).

## C. Workspace audit (from `scripts/hardware_audit.py`)

* OS: Windows 11 Home Single Language, build 26300, 64-bit
* CPU: AMD Ryzen 5 7535HS, 6 cores / 12 threads
* RAM: 15.2 GB total, about 5 GB available while auditing
* GPU: NVIDIA GeForce RTX 4050 Laptop, 6141 MiB VRAM, driver 616.87 (CUDA up to 13.4); plus AMD Radeon 660M iGPU
* Disk C: ~65 GB free of 243.5 GB (D: has 170 GB free)
* Python: 3.11.9 (Microsoft Store build); no `py` launcher, no conda, no uv
* Global packages: 29, incl. numpy 2.4.6, scipy, pandas, matplotlib, pytest; `pip check` clean
* Existing venvs: `C:\Users\<user>\.venv-mr` (unrelated project, has torch, no TF; left untouched)
* TensorFlow: not installed anywhere checked. PyTorch: not installed in the project env.
* Git 2.56.0 with git-lfs, `user.name` set; workspace was not a repo
* Workspace: empty before Phase 0

## D. Environment

Project `.venv` (Python 3.11.9): numpy 2.4.6, scipy 1.17.1, soundfile 0.14.0, PyYAML 6.0.4,
h5py 3.16.0, psutil 7.2.2, pytest 9.2.0, pytest-cov 7.1.0. `pip check`: no conflicts.
PyTorch and TensorFlow deliberately not installed (see ENVIRONMENT.md for why and how).

## E. Testing

`pytest --cov`: **128 passed, 0 failed, 1 skipped**, line+branch coverage **89%**.
Skipped: symlink test (Windows needs Developer Mode to create symlinks).
Covers config loading/invalid configs, paths, storage (exact byte counts, statuses, write guard,
disk floor), audio loading/segments/streaming/resampling (incl. anti-aliasing), validation edge
cases (missing, 0-byte, corrupt, header-only, unsupported format, silence, clipping, DC, too short,
10-minute file, wrong/low sample rate), synthetic generators, framing, per-backbone preparation,
logging, seeding, tracking (incl. failure and MLflow fallback), HDF5 store, hardware audit, and all
five scripts via subprocess.

First run had 4 failures, all investigated and fixed:
1. `--set storage.target_gb=1e-06` was parsed as a string (YAML 1.1 quirk): **real bug, fixed** in `config.py`.
2. Logging handler count included pytest's own handlers: test corrected to count ours only.
3. Framing test expected the trailing 0.4 s of a 5.4 s file to be dropped; the code keeps it by
   design (window holds 2.9 s of real audio). Test corrected, plus a new test for dropping.

Lowest coverage: `seed.py` 51% and `hardware.py` 71%, because torch/TF branches cannot run until those frameworks are installed.

## F. Smoke test (`scripts/smoke_test.py`)

Passed in 0.54 s: 9 synthetic files written and validated (9/9 ok), including a 30 s scene with two
events; per-backbone load -> resample -> window -> HDF5 round trip:
Perch 32 kHz, 11 windows of 160000 samples; PANNs 32 kHz, 11 x 160000; AST 16 kHz, 5 x 163840.
Run recorded in `outputs/experiments/<run_id>/run.json`. No metrics were produced (by design).

## G. Storage (`scripts/storage_report.py`)

Datasets 4.27 MB (synthetic only), embeddings 0, checkpoints 0, cache 0, outputs 13.5 KB,
other 0.27 MB. Budgeted total 4.55 MB of 10 GB, status OK. Environment (`.venv`) 236 MB, shown
separately and not counted (`storage.count_environments: false`).

## H. Optimization

* Storage monitor walks each directory once (pruned walk for "other"); full report in 0.45 s with a 7k-file venv.
* Validation streams 60 s blocks, so multi-hour files validate in bounded memory.
* Windowing uses strided views (no copies until the final contiguous array).
* float16 + gzip embedding storage halves size before compression.
* Removed librosa/MLflow/W&B from the core; core install is 236 MB.
* Fixed Python 3.11 reporting Windows 11 as "Windows 10" in the audit.

## I. Problems / open issues

* PyTorch not installed, so GPU use from PyTorch is not yet verified (driver/nvidia-smi are fine).
* TensorFlow cannot use the GPU on native Windows; Perch must run on Kaggle/Colab, WSL2, or CPU.
* Backbone facts in ARCHITECTURE.md are desk research; licences and Perch v2 dimensions need checking.
* All three backbones have frequency-range gaps for underwater sound (below 50 Hz, above 8/16 kHz).
* Only ~5 GB RAM was free during the audit; large batch jobs should stream from disk.
* Notebook not executed on Kaggle/Colab yet (validated as JSON + compiled code only).

## J. Acceptance checklist

| Criterion | Status |
|---|---|
| Repository structure exists | Completed and verified |
| Existing workspace inspected | Completed and verified (empty) |
| Hardware audit works | Completed and verified |
| Configuration system works | Completed and verified |
| Environment strategy documented | Completed and verified |
| Dependency strategy documented | Completed and verified |
| Storage monitoring works | Completed and verified |
| Synthetic audio can be generated | Completed and verified |
| Audio can be loaded and validated | Completed and verified |
| Unit tests implemented | Completed and verified |
| Tests actually executed | Completed and verified (128 passed) |
| Smoke test actually executed | Completed and verified |
| Errors investigated and resolved | Completed and verified (4/4 fixed) |
| Remote execution strategy documented | Implemented but not verified (notebook not run remotely) |
| Storage constraints implemented | Completed and verified |
| Phase 0 documentation exists | Completed and verified |
| No unnecessary datasets downloaded | Completed and verified |
| No unnecessary pretrained models downloaded | Completed and verified |
| Storage within limits | Completed and verified (4.55 MB budgeted) |

## K. Phase 1 readiness

Ready for dataset investigation. Config, validation, manifests, storage guard and tracking are in
place, and none of that work needs PyTorch or TensorFlow. Two decisions are needed before
the backbone work, not before dataset investigation (see L).

## Addendum: PyTorch install (2026-11-30, approved by user)

User installed torch 2.14.1+cu126 and torchaudio 2.11.0+cu126 into `.venv`. Verified: CUDA
available on the RTX 4050, GPU results match CPU, fp16 ~20.7 TFLOPS, bf16 supported. Tests
re-run: 128 passed, 1 skipped. Environment is now 4.29 GB (still reported outside the budget;
budgeted project data 4.9 MB). Lock file updated.

## L. Next steps (Phase 1)

1. Survey public underwater datasets (e.g. Watkins Marine Mammal Sound Database, NOAA/SanctSound,
   MBARI Pacific Sound, DCLDE, ShipsEar/DeepShip) for licence, size, labels, sample rate and
   class overlap; pick a subset under ~5 GB.
2. Build the dataset manifest + recording-grouped split with leakage checks.
3. Run the validator over the subset and produce an audio-quality report (sample rates, durations, clipping).
4. Check frequency content of target classes against each backbone's usable band.
5. Decide (user): install the PyTorch CUDA stack locally (~4-5 GB, outside the 8 GB data budget?) and
   whether Perch extraction runs on Kaggle.
6. Suggested 14-day plan: D1-3 data, D4-6 embeddings x3 backbones, D7-8 classifiers + comparison,
   D9-10 unknown/anomaly + events, D11 XAI, D12-13 dashboard, D14 evaluation report.
