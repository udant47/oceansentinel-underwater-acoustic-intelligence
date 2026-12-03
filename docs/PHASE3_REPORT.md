# OceanSentinel Phase 3 report: backbone benchmarking and embeddings

Date: 2026-12-01, MSI laptop. Measured outputs: `outputs/reports/embeddings/` (`checkpoint_download.json`,
`semantic_check_*.json`, `benchmark_*.json`, `extract_*.json`, `analysis.json`, `figures/*.png`, `STORAGE.txt`).
All results below are **Orcasound-Lab-specific** and come from **train + val only**; test embeddings were
extracted but never read by any analysis.

## A. Model research and checkpoint verification

| | Perch 2.0 | PANNs CNN14 | AST |
|---|---|---|---|
| Checkpoint | Kaggle `google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu` v1 (SavedModel) | Zenodo 3987831 `Cnn14_mAP=0.431.pth` | HF `MIT/ast-finetuned-audioset-10-10-0.4593`, commit f826b80d |
| Licence | Apache 2.0 | code MIT, weights CC BY 4.0 | BSD-3-Clause |
| Download size | 379.6 MB archive (392 MB extracted) | 327.4 MB | 346.4 MB |
| Checksum | none published by Kaggle; SHA-256 recorded (85218bec...) | MD5 matches Zenodo (541141fa...) | SHA-256 matches HF LFS (ae0c1e2a...) |
| Loads | yes (`tf.saved_model.load`, 1.6 s) | yes, `strict=True`, all 84 tensors | yes; only the 4 classifier-head tensors unused (expected) |
| Verified input | `inputs` (None, 160000) float32 | (N, samples) waveform | (N, 1024, 128) fbank |
| Verified outputs | `embedding` (N, 1536), `spatial_embedding` (N,16,4,1536), `label` (N,14795), `spectrogram` (N,500,128) | fc1 `embedding` 2048, `pooled` 2048, 527 AudioSet scores | `pooler` 768 ((CLS+distil)/2), last hidden (N,1214,768) |
| Front end check | inside model | checkpoint's own STFT kernels + melW reproduce our Phase 2 log-mel to 4e-5 dB | Phase 2 adapter == HF extractor (diff 0.0) |
| Determinism | identical across runs, batch 1 == batch N exactly (CPU) | identical across runs; batch 1 vs 32 max diff 1.7e-3 (cuDNN) | identical across runs; batch diff 2.0e-3 |

Implementation notes: CNN14 was ported (MIT, attribution in `src/oceansentinel/embed/panns_cnn14.py`) because
`panns_inference` would pull librosa/torchlibrosa; it loads the official state dict strictly. Perch's GPU variant
(`perch_v2`) needs TensorFlow >= 2.20 **and a GPU on Linux**, so locally the official CPU variant was used.

**Semantic check (classifier heads on 4 high-overlap train windows per class)**: vessels -> top classes
"Vehicle"/"Train" (PANNs, AST) and "Vehicle" ranked 1-3 of 14,795 (Perch); whale windows -> "Animal" (PANNs,
AST). The models' *own* labels do **not** recognise these whales zero-shot: Perch ranks *Megaptera novaeangliae*
120-2498th and *Orcinus orca* 221-392nd; AudioSet "Whale vocalization" ranks 2-289th. Checkpoints work, but
underwater classes must come from probes on embeddings, not from the original heads.

## B. Execution environments

* PyTorch backbones: `.venv` (Python 3.11.9, torch 2.14.1+cu126, transformers 5.24.1), RTX 4050 Laptop 6 GB.
* Perch: separate `.venv-tf` (tensorflow 2.22.0 CPU, Keras 3.15.1, no torch), Ryzen 5 7535HS. The two
  environments share only the framework-free core package and the HDF5 format.
* Kaggle GPU: `notebooks/kaggle_embeddings.ipynb` (thin, calls the same scripts, incl. Perch GPU variant) was
  written and syntax-checked but **not executed**: it needs your Kaggle login, which I cannot use.
  So the Perch CPU-vs-GPU comparison is **blocked**; local CPU proved practical (18.6 min for all windows).

## C. Embedding extraction (train-window manifests, all splits)

| Backbone (windows) | train | val | test | unknown_eval | unlabeled | total |
|---|---|---|---|---|---|---|
| Perch (5 s / 2.5 s) | 5,997 | 1,608 | 1,847 | 743 | 1,912 | 12,107 |
| PANNs (5 s / 2.5 s) | 5,997 | 1,608 | 1,847 | 743 | 1,912 | 12,107 |
| AST (10.24 s / 5.12 s) | 2,893 | 767 | 886 | 362 | 936 | 5,844 |

Every row stores window_id, recording_id, start/end, split, group, labels, original labels, label status,
annotation confidence, overlap/coverage, uncertainty flag, QC status, source sample rate, channel method,
padding; file attrs store backbone, checkpoint version, preprocessing version, window config, device,
precision, dimension, primary layer. Extra layers (PANNs `pooled`, AST `patch_mean`) are stored alongside.
Inference-hop (1 s) windows were **not** embedded (3x the compute for no Phase 3 use); they are deferred to
event detection.

## D. Storage

Checkpoints 1.01 GiB (Perch 392 MB, AST 331 MB, PANNs 313 MB); embeddings 97.6 MB (Perch 41.9, PANNs 35.4,
AST 25.1 MB; FP16 + gzip). Budgeted project total **3.05 GiB of 10 GiB** (target 8). Environments are reported
separately: `.venv` 4.6 GiB + `.venv-tf` 2.0 GiB = 6.57 GiB. Disk free 46.6 GB. Temporary `_seg`/`_smoke`
extraction copies were verified and deleted; the Perch archive was deleted after extraction.

## E. Numerical integrity (FP32 vs FP16)

* **Storage FP16**: cosine >= 0.9999998 to the FP32 vectors for every backbone/layer; max abs error 2.4e-4
  (Perch), 9.5e-4 (PANNs), 3.9e-3 (AST patch_mean, values up to 10.4). FP16 storage adopted.
* **Inference FP16 (autocast)**: AST cosine >= 0.999998 vs FP32 and 3.3x faster -> **adopted for AST**.
  PANNs FP16 produced **NaN** embeddings (overflow) -> **FP32 kept**. Perch: FP32 CPU only.
* All stored embeddings finite (validated per batch); no duplicate rows; PANNs fc1 `embedding` has 67.7 % of
  dimensions always zero (ReLU), the `pooled` layer 5.8 %.
* Segmented decoding (memory optimisation) vs whole-file processing: min cosine 0.9999994 over all 12,107 PANNs windows.

## F. Representation quality (train + val only)

Label policy: window tasks use `positive` single-label windows (baleen_whale, toothed_whale) and Pod.Cast
`negative` windows (srkw_negative); partial, uncertain, unannotated humpback gaps, weak vessel windows,
sperm-whale and MBARI windows are excluded. Vessels are evaluated only at recording level (mean-pooled
embeddings, vessel vs other supervised recordings). Probe: standardise + logistic regression (balanced class
weights), C chosen from {0.01, 0.1, 1} by 5-fold GroupKFold over Phase 1 recording groups; 95 % CI from a
bootstrap over groups of the out-of-fold predictions; plus the fixed train -> val split.

| Backbone / layer | 3-class calls macro-F1 (CV, 95 % CI) | SRKW call vs no-call, Pod.Cast only | Vessel recording-level | train->val calls F1 | silhouette |
|---|---|---|---|---|---|
| **Perch / embedding** | **0.824** [0.585, 0.933] | 0.903 [0.869, 0.959] | 0.925 [0.794, 1.0] | 0.866 | **0.162** |
| AST / pooler | 0.767 [0.538, 0.851] | **0.905** [0.863, 0.969] | 0.940 [0.848, 1.0] | 0.833 | 0.140 |
| AST / patch_mean | 0.631 [0.416, 0.938] | 0.897 [0.842, 0.964] | **0.959** [0.886, 1.0] | 0.867 | 0.125 |
| PANNs / pooled | 0.612 [0.392, 0.755] | 0.825 [0.790, 0.881] | 0.909 [0.766, 1.0] | 0.644 | 0.056 |
| PANNs / embedding (fc1) | 0.558 [0.332, 0.741] | 0.829 [0.779, 0.900] | 0.721 [0.532, 0.870] | 0.675 | 0.071 |

Per class (3-class, CV): Perch baleen P 1.00 / R 0.73, toothed 0.75 / 0.88, no-call 0.75 / 0.91; PR-AUC baleen
0.9996, toothed 0.919, no-call 0.889; ECE 0.11. PANNs fc1 baleen recall only 0.26 (PR-AUC 0.58).
Calibration (ECE): AST pooler best on SRKW detection (0.013), Perch 0.058, PANNs 0.045.

Visual inspection (`figures/*_umap.png`, `*_pca.png`): Perch separates humpback, SRKW calls and the SRKW
background most cleanly; SRKW calls and no-call windows partly overlap in all models (expected: same
recordings, calls are short within 5 s). Vessel windows form **one cluster per passage** and MBARI excerpts
one cluster per excerpt in every backbone: embeddings strongly encode recording/session identity, which is
why recording-group-aware evaluation is essential.

Interpretation and caveats:
* Humpback windows have only 2 independent days in train+val; the 3-class CV holds one day out, so the wide
  CIs reflect cross-day generalisation with almost no data. Humpback vs Orcasound-podcast differences are also
  confounded with sample rate (44.1 vs 20 kHz), recording year and channel setup.
* The cleanest comparison is SRKW detection within Pod.Cast (same recording chain): Perch 0.903 and AST 0.905
  are statistically indistinguishable; both beat PANNs (~0.83, CIs barely overlap).
* AST uses 10.24 s windows (fewer, longer examples), so its numbers are not on identical windows. Perch and
  PANNs share identical windows.
* Vessel recording-level results (80 recordings, 17 vessel) are confounded with source and have wide CIs.

## G. Model comparison

| | Perch 2.0 | PANNs CNN14 | AST |
|---|---|---|---|
| Best layer | embedding (1536) | pooled (2048) | pooler (768) |
| Calls 3-class F1 | **0.824** | 0.612 | 0.767 |
| SRKW detection F1 | 0.903 | 0.825 | **0.905** |
| Vessel (recording) F1 | 0.925 | 0.909 | **0.940** |
| Local throughput | 10.9 win/s CPU (132 s/audio h) | 115.6 win/s GPU FP32 | 31.6 win/s GPU FP16 |
| Bandwidth | 0-16 kHz | 50 Hz-14 kHz | 0-8 kHz |

## H. Performance (measured)

| Configuration | windows/s | s per audio hour (train hop) | peak RAM | peak VRAM |
|---|---|---|---|---|
| PANNs GPU FP32 bs32 / bs64 / bs8 | 244 / 238 / 177 | 5.9 / 6.1 / 8.1 | ~1.9 GB | 1.15 / 1.97 / 0.54 GB |
| PANNs GPU FP16 bs32 | 399 (NaN outputs) | 3.6 | 2.2 GB | 0.89 GB |
| PANNs CPU FP32 bs8 | 12.2 | 118 | 1.9 GB | - |
| AST GPU FP32 bs32 | 15.7 | 44.8 | 1.2 GB | 1.81 GB |
| AST GPU FP16 bs32 / bs64 | 51.2 / 51.0 | 13.7 / 13.8 | 1.9 / 2.1 GB | 1.33 / 2.30 GB |
| AST CPU FP32 bs8 | 1.5 | 482 | 2.0 GB | - |
| Perch CPU FP32 bs1 / bs8 / bs32 | 4.0 / 10.4 / 12.0 | 360 / 138 / 120 | 1.9 / 2.0 / 3.3 GB | - |

Full extractions (incl. decoding/resampling): PANNs 104.8 s (12,107 windows), AST 185.2 s (5,844),
Perch 1,114.8 s (12,107, batch 16).

## I. Testing

`.venv`: **203 passed, 2 skipped** (symlink test; Perch test needs TensorFlow). `.venv-tf`: Phase 3 tests
**9 passed, 4 skipped** (torch-only tests), including the real Perch SavedModel test. 13 new Phase 3 tests cover
checkpoint loading (all three), shapes, finite outputs, determinism, batch consistency, CPU vs GPU agreement,
FP16 policy, FP16 storage fidelity, HDF5 metadata/layers/duplicate refusal, extraction identity and split
preservation, resume after a simulated crash, segmented-decoding equivalence, probe filtering, vessel weak labels,
unknown/unlabelled exclusion. Fixed during testing: FP16-on-CPU was only rejected at call time (now at
construction); embedding path now inside `data/embeddings` so the storage monitor counts it.

## J. Optimisation (measured)

* Segmented decode + resample (300 s blocks, 1 s margins): extraction peak RAM 4.35 GB -> 2.13 GB (PANNs),
  same speed (115.6 vs 118.1 win/s), embeddings unchanged (cosine >= 0.9999994).
* AST FP16 autocast: 15.7 -> 51.2 win/s (3.3x) with cosine >= 0.999998.
* PANNs batch 8 -> 32 on GPU: 177 -> 244 win/s; 64 gives no further gain and +0.8 GB VRAM.
* Perch batch 1 -> 16/32: 4.0 -> ~11-12 win/s; batch 32 costs +1.3 GB RAM, so batch 16 was used.

## K. Limitations

* Kaggle GPU runs (incl. Perch GPU variant) not executed: need your Kaggle account.
* Single site (Orcasound Lab), one species per supervised class, 2 humpback days in train+val: CIs are wide and
  overlapping; differences between Perch and AST are not statistically separable on SRKW detection or vessels.
* Embeddings encode recording identity strongly; any non-grouped evaluation would be badly optimistic.
* Sperm-whale presence remains unverified; MBARI unlabelled. No unknown-class performance is claimed.
* Paired significance tests between backbones were not run (AST uses different windows).

## L. Phase 4 readiness

Recommendation: **Perch 2.0 embeddings as the primary backbone** for Phase 4 (best overall call separability,
best humpback recall and PR-AUC, ties on SRKW detection, widest bandwidth, deterministic, runs locally on CPU),
with **AST pooler as the comparison/fallback** (equal on SRKW detection and vessels, better calibrated, 5x faster
on the laptop GPU). PANNs is consistently weakest and can be dropped. The choice is provisional: confirm on the
untouched test split only once, at the end of Phase 4. Ready: embeddings for all splits, aligned metadata,
verified FP16 storage.
