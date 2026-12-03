# Environments, dependencies and remote execution

## Strategy: one lean core, two optional backbone stacks

| Environment | Where | Contents | Status |
|---|---|---|---|
| `.venv` (core) | local, Python 3.11.9 | numpy, scipy, soundfile, PyYAML, h5py, psutil, pytest(-cov) | **installed, verified** |
| `.venv` + torch | local GPU (RTX 4050) or Kaggle/Colab | core + torch 2.14.1+cu126, torchaudio 2.11.0+cu126 (transformers later) | **installed 2026-11-30, GPU verified**; env now 4.29 GB |

GPU check (2026-11-30, RTX 4050 Laptop, compute 8.9, 6 GB): `torch.cuda.is_available()` True,
fp32 4096x4096 matmul matches CPU (max rel. error 2.7e-6), ~4.7 TFLOPS fp32 / ~20.7 TFLOPS fp16,
bf16 supported, fp16 autocast conv and torchaudio MelSpectrogram run on GPU, peak 450 MB VRAM.
Note: torchaudio 2.11 with torch 2.14 imports and runs fine (`pip check` clean), but its release
lags torch; prefer the backbones' own front ends over torchaudio-specific features.
| `.venv-tf` (Perch) | Kaggle/Colab (Linux GPU) or WSL2; native Windows = CPU only | core + tensorflow + tensorflow-hub | Phase 2 |

Why not one environment: TensorFlow and PyTorch both pin CUDA/cuDNN and protobuf/numpy ranges,
and TensorFlow has no GPU support on native Windows since 2.10. Putting them together risks
conflicts and gains nothing, because the HDF5 embedding store is the only interface between them.
Why not conda: plain `venv` + pip is lighter, already available, and matches Kaggle/Colab.

Audio libraries: `soundfile` (libsndfile: WAV/FLAC/OGG/MP3, partial reads, streaming blocks) and
`scipy.signal.resample_poly` (anti-aliased polyphase resampling). `librosa` was not added: it pulls
numba/llvmlite and is not needed until feature work, where torchaudio (in the torch env) or
the backbones' own front ends are the better fit.

## Install (local, Windows)

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m pytest
```

For bit-exact versions use `requirements/lock-windows-py311.txt` instead of `requirements.txt`.

When the PyTorch stack is approved (driver 616.87 supports CUDA up to 13.x, so any current cu12x wheel works):

```bash
.venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements/torch.txt
.venv\Scripts\python scripts/hardware_audit.py   # confirms torch sees the GPU
```

## Reproducibility

`utils.seed.set_seed` seeds Python, NumPy, and PyTorch/TensorFlow when installed; every script
seeds from `project.seed`. `project.deterministic: true` also enables deterministic torch/TF kernels.

Known limits: GPU kernels (cuDNN convolutions, atomics in scatter/index ops) can differ run to run
unless deterministic mode is on, and results differ between GPU models, CUDA versions and CPU vs
GPU. Resampling and synthetic data are deterministic. Dataset splits are seeded separately
(`data.split_seed`) and grouped by recording to avoid window leakage.

## Remote execution (Kaggle / Colab)

`notebooks/remote_runner.ipynb` is a thin runner: it clones the repo (or copies a Kaggle dataset
upload), installs one stack, installs the package in editable mode, and calls the same scripts
used locally. No logic is duplicated in notebooks. Paths resolve via `OCEANSENTINEL_ROOT`.

Practical constraints for later phases:
* Kaggle: ~30 GPU h/week (T4/P100, 16 GB), 20 GB `/kaggle/working`, 12 h sessions. Colab free:
  T4, sessions can drop, so embedding extraction must be resumable (append-only HDF5 per recording).
* Prefer extracting embeddings once remotely, downloading the compact HDF5 files, and training
  the small classifier heads locally (CPU or RTX 4050).
* Mixed precision (fp16) for inference on T4/RTX 4050; batch size chosen from `hardware.max_vram_gb`.
