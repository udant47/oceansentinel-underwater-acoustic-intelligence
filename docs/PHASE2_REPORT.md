# OceanSentinel Phase 2 report: audio preprocessing

Date: 2026-12-01. Everything was executed on the MSI laptop. Numbers come from
`data/processed/preprocessing_summary.json`, `outputs/reports/preprocess/experiments.json` and the reports
rendered from them (`outputs/reports/preprocess/*.md`).

**Correction to Phase 1:** the Phase 1 report said the dataset holds 9.6 h of audio. The measured total is
**8.44 h** (113 recordings); 9.6 h was an arithmetic error. `docs/PHASE1_REPORT.md` has been corrected.

## A. Phase 1 integration

Reused, read-only: `data/manifests/recordings.csv`, `annotations.csv` (splits, groups, labels, uncertain
flags), `configs/datasets.yaml` (taxonomy). Reused code: `data/audio_io.resample` (polyphase),
`data/windows.window_starts`, `data/manifest` and `data/taxonomy` classes, `utils/storage`,
`utils/tracking`, `utils/config`, `scripts/_common.py`. A test checks that Phase 1 manifests are byte-identical
after preprocessing.

New: `configs/preprocess.yaml`; `src/oceansentinel/preprocess/` `channels.py`, `qc.py`, `normalize.py`,
`windowing.py`, `adapters.py`, `pipeline.py`, `experiments.py`; scripts `preprocess_run.py`,
`preprocess_experiments.py`, `preprocess_reports.py`; docs `docs/preprocessing/BACKBONE_SPEC.md`; tests
`tests/test_preprocess_phase2.py`. Storage monitor now counts `data/processed` under `metadata`.
`transformers` was installed (used only to verify the AST feature extractor; no weights downloaded).

## B. Backbone research (details and sources in docs/preprocessing/BACKBONE_SPEC.md)

| | Perch 2.0 | PANNs CNN14 | AST |
|---|---|---|---|
| Rate | 32 kHz | 32 kHz | 16 kHz |
| Input | (N, 160000) waveform | (N, samples) waveform | (N, 1024, 128) Kaldi fbank |
| Normalisation | per-frame mean removal, peak 0.25 | none | (x + 4.268) / 9.138 |
| Front end | inside model | inside model (1024/320, 64 mel, 50-14 kHz) | in adapter |
| Embedding | 1536 | 2048 | 768 |
| Licence | Apache 2.0 | code MIT, weights CC BY 4.0 | BSD-3-Clause |

Verification: our AST adapter matches Hugging Face exactly (max diff 0.0); our PANNs mel filterbank matches
the librosa-equivalent filterbank to 2.4e-8. Perch's internal spectrogram cannot be checked without
downloading the model; only its documented waveform interface is implemented.

## C. Preprocessing architecture

Per recording, one streaming decode: channel decision -> 100 ms frame statistics and 1 s band energies
-> recording QC -> window rows for four window configs, each with label status, annotation overlap,
uncertainty and window QC. Output is **metadata only** (`data/processed/`, 1.15 MB of gzip CSV). Model
inputs are regenerated on demand by the adapters (`get_adapter(name).prepare(waveform, sr, windows)`):
the common intermediate (channel-selected waveform) is resampled once per target rate, and Perch and
PANNs share the 32 kHz signal and the 5 s window manifests.

## D. Channel handling (Experiment A, train/val only)

* Humpback (6 stereo files): channels are the same signal with a 0.35 dB gain difference
  (corr 1.00). Event-band SNR is identical for left, right, mean and louder channel (e.g. 8.14 dB for each).
  Policy: **mean**.
* Vessels (17 stereo files): channels are **uncorrelated** (|corr| <= 0.09), i.e. two independent hydrophones.
  Averaging lowered vessel-passage contrast (p95-p10 of 1 s, 10-1000 Hz RMS): median 6.38 dB for mean vs
  6.64 dB for the louder channel, and the louder channel was >= mean in 14 of 15 dev recordings.
  Policy: **louder channel** (`energy_select`). (The first policy averaged these; changed after this result.)
* Anti-phase protection: an anti-phase test signal averages to silence (-inf dB); the policy selects one channel.
* Final methods: Pod.Cast/sperm/MBARI mono `first`; humpback `mean` (6) / `first` (1 mono); vessels `energy_select` (17).

## E. Resampling (Experiment B)

Source rates 16, 20, 44.1, 250 kHz -> targets 32 kHz (Perch, PANNs) and 16 kHz (AST). Compared on synthetic
tones and timing:

| Method | max error <= 80 % Nyquist | error at 90 % | alias attenuation (1.25-1.8x Nyquist) | edge artefact | s / audio h (44.1->32 k) |
|---|---|---|---|---|---|
| polyphase, Kaiser beta 5 (**chosen**) | 0.018 dB | -0.66 dB | 57.3 dB | none | 2.4 |
| polyphase, Kaiser beta 10 | 0.165 dB | -1.52 dB | 49.7 dB | none | 2.1 |
| FFT (scipy.signal.resample) | 0.0 dB | 0.0 dB | 171 dB | wrap-around leak (RMS 0.004-0.017 after a step) | 1.9 |
| torchaudio sinc | 0.53 dB | -2.43 dB | 45.3 dB | none | 0.7 |

Polyphase Kaiser-5 keeps calls up to 80 % of Nyquist within 0.02 dB and suppresses in-band aliases by
>= 57 dB without circular edge effects; tests assert < 0.1 dB passband error and > 50 dB alias suppression
for every rate pair in the data. Information lost: AST loses everything above 8 kHz (9.2 % of humpback
recording energy, 1 % of Pod.Cast); 250 kHz sperm-whale audio loses content above 16 kHz (Perch/PANNs).

## F. Normalisation (Experiment C)

Window RMS medians differ by only 2.4 dB between labels (SRKW-negative -36.9, toothed -36.1, baleen -34.5,
vessel -34.6 dBFS) and vary 1.2-3.0 dB within recordings. Per-window peak/RMS normalisation would erase
those differences without any measured benefit. **Chosen: no normalisation** for PANNs and AST (their
pretrained front ends expect raw waveform scale) and **perch-hoplite per-frame normalisation** for Perch
(required by how Perch is used officially). Recording/ window RMS and peak are kept in metadata, so intensity
can be added back as a feature. `peak`, `rms` and `recording_rms` strategies are implemented and tested for
later ablations. LUFS was not implemented (human-hearing weighting is meaningless for hydrophone data).

## G. Quality control

* 113/113 recordings **valid**; no clipping, dropouts, silence or DC issues at recording level. Recording
  RMS ranges from -49 dBFS (MBARI, stationary) to -16.5 dBFS. Max clip ratio 8e-6.
* Windows (train_5s): 11,863 valid, 244 uncertain (touch excluded/uncertain annotations); 0 invalid.
* Experiment E: a -40 dBFS amplitude rule would have discarded 10.6 % of positive dev windows, so no
  amplitude rule is used; low level never makes audio invalid.
* Note: 4 Pod.Cast files peak above 0 dBFS (up to +1.57 dBFS; float WAVs kept from Phase 1); clip ratio stays
  below the warning threshold.

## H. Window generation

| Config | Window / hop | Backbones | Windows |
|---|---|---|---|
| train_5s | 5 s / 2.5 s | Perch, PANNs | 12,107 |
| infer_5s | 5 s / 1 s | Perch, PANNs | 30,025 |
| train_ast | 10.24 s / 5.12 s | AST | 5,844 |
| infer_ast | 10.24 s / 1 s | AST | 29,444 |

Experiment D (dev events): SRKW calls median 1.56 s (p95 2.97 s), humpback 0.75 s (p95 3.05 s). A 5 s window
fully contains 97.1 % of events (2 s: 59 %, 3 s: 83 %, 10.24 s: 99.8 %) while an event fills a median 26 % of
it. 5 s is kept for Perch/PANNs (Perch's native length); AST keeps its fixed 10.24 s input rather than padding
half of every window. Every window carries recording_id, window_id, source, parent path, times, padding,
source rate, channel method, preprocessing version, split, group, label status, labels, original labels,
overlap/coverage, annotation confidence, uncertainty flag, bag_id and window QC.

train_5s label status: train 2,188 positive / 598 negative / 1,439 weak / 1,588 unannotated / 124 partial /
60 uncertain; val 236 / 304 / 360 / 687 / 21 / 0; test 712 / 257 / 240 / 591 / 44 / 3; unknown_eval 743;
unlabeled 1,912.

## I. Annotation alignment

Status rules: `positive` if overlap >= min(0.5 s, event length); `partial` below that (never negative);
`uncertain` if touching an uncertain/excluded annotation (e.g. Pod.Cast `?`, humpback `Whistle`);
`negative` only for Pod.Cast (whose README states unlabelled time is negative); `unannotated` for gaps between
humpback selections (exhaustiveness not stated); `weak` with `bag_id` for vessels (no invented boundaries);
`unknown_holdout` for sperm whale; `unlabeled` for MBARI. Overlap seconds and coverage are stored so the
threshold can be changed without regenerating windows.
Experiment F (dev): 1,951/1,951 usable events have at least one positive window, including all 24 events at
file boundaries; 0 negative windows overlap uncertain annotations.

## J. Testing

Full suite **191 passed, 1 skipped (symlink), 0 failed**; 34 new Phase 2 tests covering all 26 required items
(loading, rate detection, mono, stereo policy, anti-phase, resampling, anti-aliasing for every rate pair,
normalisation, clipping, silence, DC, dropouts, level jumps, window boundaries, short/long audio, alignment,
partial overlap, uncertainty, split inheritance, vessel weak labels, unknown, unlabelled, adapter shapes incl.
padding, AST == Hugging Face, invalid audio, storage metadata, reproducibility, Phase 1 manifests untouched).
Issues found while testing: two wrong test expectations (normalisation arithmetic; a tone at a band edge)
were corrected; the QC dropout check correctly flagged a zero-run ending on a sine's first zero sample.

## K. Performance (BENCHMARK.md)

* Full run, 8.44 h of audio, 4 threads: **30.7 s (3.6 s per audio hour)**, peak RSS 1.08 GB.
  1 thread: 73.7 s (8.7 s/h), peak 0.77 GB.
* Adapters (60 s of 44.1 kHz audio, incl. resampling): Perch 0.054 s, PANNs 0.063 s (+ features), AST 0.057 s.
  Per window: 0.64 MB (Perch/PANNs float32), 0.52 MB (AST).
* Storage: budgeted 1.94 GiB of 10 GiB (unchanged data + 3.8 MB metadata); `.venv` 4.45 GiB (incl. transformers).

## L. Optimisation (measured)

* Streaming channel analysis (process peak RSS during the analysis step, measured): 30-min stereo humpback file
  304 MB -> 61 MB; 250 kHz sperm-whale file 418 MB -> 63 MB. Full-run peak RSS 1.54 GB -> 1.05-1.08 GB
  (4 threads) and 1.00 GB -> 0.77 GB (1 thread).
* Block cap of 2 M samples for high-rate audio (bounded memory for 250 kHz).
* 4 threads vs 1: 2.4x faster on the full run.
* Metadata-only outputs: 1.15 MB of window manifests instead of three resampled audio copies (~several GB).

## M. Limitations

* All supervised data still come from **Orcasound Lab only**; every result must be stated as Orcasound-Lab-specific.
* Humpback: 7 recordings, 3 independent days; val has 16 humpback calls (236 positive val windows overall).
* Vessel labels are recording-level; windows are `weak` and need multiple-instance learning or similar.
* Humpback gaps are `unannotated`, not negatives, so humpback-vs-background training has no verified negatives.
* Perch's internal spectrogram is unverified (model not downloaded); Perch v2 GPU variant needs TF >= 2.20 + GPU
  (Linux/Kaggle); the CPU variant exists.
* AST discards > 8 kHz content; PANNs ignores < 50 Hz.

## N. Phase 3 readiness

Ready for embedding extraction: window manifests, channel decisions, QC and verified adapters exist for all three
backbones; splits are inherited unchanged and leakage checks from Phase 1 still hold. Phase 3 needs: a decision on
where Perch runs (Kaggle GPU or `perch_v2_cpu` locally), checkpoint downloads (~0.33 GB PANNs, ~0.35 GB AST,
Perch size to be measured), and an embedding budget (train_5s x 2048-d float16 ~ 50 MB per backbone).
