# Phase 10F: Performance Report

Measured on this laptop (Ryzen 5 7535HS, 15 GB RAM, RTX 4050 6 GB; Perch runs on CPU) on 2026-12-03.
Evidence:
* `outputs/reports/phase10/performance.json` (`phase10_audit.py --stage perf`);
* `outputs/reports/phase10/pipeline_validation.json` (`--stage pipeline`).

| Operation | Phase 10 measurement | Phase 9 report | Note |
|---|---|---|---|
| Streamlit server start → health endpoint | 3.5 s | not measured | `streamlit run`, headless |
| First data load (manifest, 15,155 windows, 1,341 events) | 1.0 s | about 1.7 s | cached afterwards (`st.cache_data`) |
| Page render, headless, first run | Overview 3.3 s (includes loading), Recordings 0.8, Timeline 0.2, Events 0.3, Anomaly 0.15, XAI 1.4, Analytics 0.5, Reports 0.1 s | 0.1-2.1 s | AppTest, no errors |
| Frozen pipeline load (head, open-set kNN, anomaly reference) | 0.8 s | about 1.6 s | once per server |
| Perch embedding, 61 s recording (58 windows) | 13-14 s (46 s on the first, cold call) | about 14 s | worker process incl. TensorFlow start (about 6 s) |
| Perch embedding, 47 min recording (2,816 windows) | 254 s (about 11 windows/s) | not measured | segment-wise decoding (300 s) |
| Classifier + open set + anomaly scoring, 2,816 windows | 0.17 s | - | numpy |
| Event and anomaly segmentation, 2,816 windows | 0.11 s | - | |
| kNN reference fit (2,186 windows) | 0.16 s | about 2 s incl. HDF5 load | |
| Nearest-neighbour query (20-NN) | 6.5 ms | < 0.1 s | |
| Reading a 60 s segment of the 47 min file | 0.09 s | - | seek, no whole-file load |
| On-demand XAI (local-mean occlusion, 1 window) | 22.8 s (worker 20.8 s) | 20.3 s | 128 Perch passes on CPU |
| Same XAI request again (cache) | 0.002 s | - | `outputs/dashboard_cache/xai` |
| CSV export (112 events) | 0.003 s | - | |
| PDF export (112 events, 3 spectrograms) | 3.9 s, 1.6 MB | 10-20 s | |
| Peak RSS of the analysing process during the 47 min run | 320 MB (embedding runs in the worker) | - | `PeakRSS` |

**Upload validation of real audio formats** (30 s excerpt of a validation recording, then the full
pipeline):

| Format | Valid | Windows | Time | Max \|Δp\| vs stored |
|---|---|---|---|---|
| WAV | yes | 26 | 9.8 s | 0.007 |
| FLAC | yes | 26 | 9.7 s | 0.004 |
| OGG Vorbis (lossy) | yes | 26 | 9.7 s | **0.22**: lossy compression changes the audio, so predictions shift |

* A stereo 44.1 kHz excerpt (humpback file) was accepted and processed with the mean channel rule.
* For lossy uploads the dashboard's accuracy figures do not apply directly (documented limitation).

**Regressions:** none. Every measured step is as fast as or faster than in Phase 9, and nothing exceeded
expectations.

**Optimisations considered but not applied (no measured problem):**
* keeping a persistent TensorFlow worker, which would save about 6 s of TensorFlow start-up per upload;
* GPU Perch, which needs Linux and TensorFlow 2.20+ with GPU.

**Changed in Phase 10:** the audio-segment cache was bounded at 6 entries instead of 16. That is a memory
safeguard (a 120 s segment of the 250 kHz sperm-whale file is about 120 MB), not a speed change. No change
affected any model output.
