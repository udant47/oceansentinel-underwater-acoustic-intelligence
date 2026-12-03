# Phase 10G: Storage and Dependency Report

Date: 2026-12-03. Evidence: `outputs/reports/phase10/storage.json` (`phase10_audit.py --stage storage`) and
`scripts/storage_report.py`. **Nothing was deleted or uninstalled.**

## 1. Footprint

| Category | Size | Notes |
|---|---|---|
| `data/raw` (audio) | 2.08 GB | humpback 0.99, vessels 0.56, Pod.Cast 0.32, sperm 0.11, MBARI 0.10 GB |
| `data/embeddings` | 0.18 GB | inference Perch 55 MB, Perch 42, PANNs 35, AST 25, Phase 7 synthetic 19, Phase 5 chain-matched 6 MB |
| `data/{synthetic, manifests, processed}` | 9 MB | |
| `checkpoints` | 1.08 GB | Perch 410 MB, AST 346 MB, PANNs 327 MB |
| `outputs` | 45 MB | Phase 8 28 MB, reports 7, Phase 7 4, experiments 3, dashboard exports 1.4, cache 0.4 MB |
| src, tests, scripts, docs, configs | about 3 MB | |
| **Project data (everything except environments)** | **about 3.4 GB** | target 8 GB: met |
| `.venv` (PyTorch, analysis, dashboard) | 5.42 GB | torch 4.25 GB (CUDA build), llvmlite 0.12, scipy 0.12, transformers 0.12, pyarrow 0.09 GB |
| `.venv-tf` (TensorFlow, Perch) | 2.00 GB | tensorflow 1.55 GB |
| **Total project folder** | **about 10.8 GB** | above the 10 GB operational limit because of the environments |
| pip download cache (outside the project) | 3.53 GB | `%LOCALAPPDATA%\...\pip\cache` |

**Units.** This table uses decimal GB (10^9 bytes). `scripts/storage_report.py`, and therefore Phase 9, used
binary GiB labelled "GB". In those units the same folder is 3.16 GiB of project data, 6.90 GiB of
environments and 10.07 GiB in total. The footprint did not change between Phase 9 and Phase 10 apart from
under 2 MB of Phase 10 evidence.

**Largest individual files:**
* Perch variables, 407 MB;
* AST `model.safetensors`, 346 MB;
* PANNs `.pth`, 327 MB;
* six humpback FLAC files, 150-180 MB each.

**Duplicate files ≥ 1 MB (content hash): none.**

## 2. What is needed for what

| Path | Size | Purpose | Required? | Recommendation | Risk if removed |
|---|---|---|---|---|---|
| `checkpoints/perch/` | 410 MB | deployed backbone; uploads, on-demand XAI | **yes** | keep | dashboard uploads and XAI stop working |
| `checkpoints/ast/` | 346 MB | challenger; Phase 3-5 benchmarks, Phase 8 IG | for reproducing Phases 3-5 and 8 only | keep unless reproducibility of the AST comparison is not needed | AST experiments cannot be rerun; Phase 8 IG cannot be recomputed |
| `checkpoints/panns_cnn14/` | 327 MB | Phase 3/4A benchmark only | for reproducing Phase 3/4A | **optional candidate** | PANNs benchmark cannot be rerun (embeddings remain) |
| `data/embeddings/panns_cnn14/` | 35 MB | Phase 3/4A probe results | for reproducing Phase 4A | keep (small) | PANNs rows of Phase 4A cannot be recomputed |
| `data/embeddings/_p7_synthetic/` | 19 MB | Phase 7 synthetic experiment | for reproducing Phase 7 synthetic tables | keep (small) | |
| `data/embeddings/_p5_chainmatched/` | 6 MB | Phase 5 chain-control | for Phase 5 | keep | |
| `outputs/phase8/attributions*` | 28 MB | XAI page, Phase 8 evidence | **yes** (dashboard) | keep | XAI page loses its saved maps |
| `outputs/dashboard_cache/xai/` | 0.4 MB | on-demand XAI cache (capped at 200 files) | no | can be cleared at any time | recomputed on demand (about 20 s each) |
| `outputs/dashboard_exports/` | 1.4 MB | generated PDFs | no | user's choice | |
| `outputs/phase10_tmp/` | < 1 MB | Phase 10 test audio | no | can be removed | none |
| `cache/` (root) | 0 B | empty | no | - | - |
| pip cache (outside project) | 3.53 GB | downloaded wheels | no | **candidate**: `pip cache purge` | reinstalling needs a download |
| `.venv` torch CUDA build | 4.25 GB | AST/PANNs extraction and IG on GPU; dashboard imports only CPU parts | yes for GPU experiments | keep; a CPU-only torch would save about 2.5 GB but slows AST/PANNs | rebuilding the env is a large download |

**Cleanup candidates, for your decision (none executed):**
1. Purge the pip cache: about 3.5 GB, outside the project, no effect on the project.
2. Delete `outputs/phase10_tmp/`: under 1 MB.
3. Clear `outputs/dashboard_cache/xai/`: 0.4 MB.
4. Optionally archive `checkpoints/panns_cnn14/` (327 MB) off-laptop. This only affects rerunning the
   Phase 3/4A PANNs benchmark.

None of these brings the folder under 10 GB by itself except replacing the CUDA torch build, which I do
**not** recommend while AST/PANNs reproducibility matters.

## 3. Dependencies

| Check | `.venv` | `.venv-tf` |
|---|---|---|
| `pip check` | No broken requirements found | No broken requirements found |
| Packages | 102 | 49 |
| Python | 3.11.9 | 3.11.9 |
| Key versions | numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, torch 2.14.1+cu126, transformers 5.24, streamlit 1.52.2, plotly 6.5.0, pandas 2.3.3, h5py 3.16, protobuf 6.33.6, pillow 12.3 | numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, tensorflow 2.22.0, h5py 3.14, protobuf 7.36.2 |

**Compatibility points:**
* **scikit-learn and numpy are identical in both environments.** That is required, because the joblib heads
  are unpickled in both.
* h5py and protobuf differ between environments. That is harmless: the HDF5 files written by one are read by
  the other in the tests and the dashboard.
* Streamlit pinned pillow to 12.3 (from 13.0) in `.venv`; the full suite passes.
* `umap-learn` (and its `llvmlite`/`numba`, about 0.16 GB) is used only by Phase 3/7 analysis figures. It is
  not needed by the dashboard; keep it for reproducibility.
* Requirement files: `requirements/{base,dev,torch,perch-tf,dashboard}.txt` plus a Windows lock file. The
  dashboard packages are installed only in `.venv`.

**Risks:**
* scikit-learn 1.9 deprecations (`penalty`) are already handled.
* Streamlit warned that `use_container_width` is deprecated; replaced with `width` in Phase 9.
* TensorFlow 2.22 on native Windows is CPU-only; GPU Perch would need Linux.
