# OceanSentinel methodology (as implemented)

Each section names what is **pretrained** (used as is), **frozen** (fitted once, then never changed),
**trained** (fitted in this project) or **benchmark only**. Details and numbers are in the phase reports cited.

## 1. Data acquisition (Phase 1)

* **Sources:**
  * Orcasound: Pod.Cast SRKW call annotations, humpback Raven annotations, vessel passages, sperm-whale clips;
    CC BY-NC-SA 4.0.
  * MBARI Pacific Sound: monthly 10-minute samples; CC BY 4.0.
  * Total: 113 recordings, 8.44 h, 1.94 GB.
* **Manifest:** every recording has a sha256, sample rate, channels, duration, site, date, licence and
  annotation scope (`data/manifests/recordings.csv`). Annotations keep their original label, a mapped label,
  a confidence and an exclusion reason.
* **Splits (`data/splits.py`):** grouped by recording session (47 groups). Near-duplicate audio was found by
  FFT cross-correlation and merged into one group. Roles:
  * train / val / test for labelled data;
  * `unknown_eval` for sperm whale (unverified);
  * `unlabeled` for MBARI.

  Leakage checks are in Phase 1 and Phase 10B.

## 2. Audio preprocessing (Phase 2)

* **Channel rule per recording:**
  * first channel for mono or identical channels;
  * mean for correlated stereo (humpback);
  * energy select for vessel stereo files, decided by an experiment.
* **Resampling:** polyphase, once per recording to each backbone's rate (32 kHz Perch/PANNs, 16 kHz AST).
* **QC:** clipping, silence, DC, dropouts, level jumps, band energy. QC informs but does not drop windows.
  An amplitude rule would have removed 10.6 % of positive windows.
* **Normalisation:**
  * Perch: perch-hoplite per-window mean removal and peak normalisation to 0.25, as Perch is used officially;
  * PANNs/AST: raw waveform scale, as their front ends expect.

## 3. Windowing

* `train_5s`: 5 s windows, 2.5 s hop (training and evaluation of the classifier).
* `infer_5s`: 5 s windows, 1 s hop (events and dashboard).
* `train_ast` / `infer_ast`: 10.24 s windows.
* The last window is aligned to the file end. Each window stores its label status (positive, negative,
  partial, uncertain, unannotated, weak), overlap with events and QC.
* A window is SRKW-positive if it overlaps a verified call by ≥ min(0.5 s, call length).

## 4. Log-mel features

* No hand-crafted classifier features are used.
* Perch computes its own 128-bin mel spectrogram internally (measured: HTK mel 60-16,000 Hz, 10 ms frames).
* PANNs uses its checkpoint's own STFT kernels and mel matrix (reproduced to 4e-5 dB in Phase 3).
* AST uses the Kaldi fbank (128 bins).
* The dashboard's log-mel spectrogram is a display of the audio only.

## 5. Pretrained embeddings and benchmarking (Phase 3, 4A)

* **Pretrained, frozen backbones:**
  * Perch 2.0 (TensorFlow, 1536-d, bird and wider bioacoustics);
  * PANNs CNN14 (2048-d, AudioSet; **benchmark only**);
  * AST (768-d, AudioSet; **challenger**).
* None of them recognised these whales zero-shot with its own head (Phase 3), so all tasks use probes trained
  on the embeddings.
* Phase 4A compared linear probes on all three backbones with recording-group CV on train only. Perch was
  chosen as primary; AST stayed as challenger.

## 6. Classifier (Phase 4A-4B): trained, then frozen

* **Task:** SRKW call present in a 5 s window vs not (verified SRKW-free Pod.Cast time). It is not a
  multi-species classifier.
* **Optimisation:** a protocol written in advance; train-only grouped 5-fold CV, primary metric OOF PR-AUC,
  adoption only above a noise margin, fixed Optuna budget.
* **Selected model:** StandardScaler + L2 logistic regression (C = 1, balanced), threshold 0.5.
* **Calibration:** temperature scaling (T = 1.60) fitted on train OOF predictions (Phase 5).
* Validation was used once, at the end of Phase 4B; test once, in Phase 5.

## 7. Open-set recognition (Phase 5): frozen

* **Score:** cosine distance to the nearest of 1,478 training Pod.Cast windows (kNN-1, Sun et al. 2022 style).
  Max-softmax and energy were tested and rejected: for a binary head they rank "SRKW-ness", not unfamiliarity.
* **Threshold:** 0.640, the 95th percentile of *known* validation windows, so no unknown labels are used.
* **Low-confidence band:** 0.5 ± 0.2225 (covers 50 % of train OOF errors).
* **States, in order:** `potentially_unfamiliar` → `low_confidence` → `known_positive` / `known_negative`.
* **Benchmark:** humpback calls are the only verified class unseen by the classifier; a chain-matched copy
  controls for the recording chain.

## 8. Event detection (Phase 6): rules chosen on validation, then frozen

* Runs of `known_positive` windows (1 s hop). Low-confidence windows may extend an event but never start one;
  unfamiliar windows always break events.
* Selected on validation from 108 configurations: runs need ≥ 3 positives; no gap bridging; both ends shrunk
  by 2 s (to window centres).
* **Matching:** verified SRKW calls merged into bouts (gap < 2 s); one-to-one Hungarian matching on IoU at
  0.1, 0.3 (primary) and 0.5; FP per annotated hour.
* Event score = mean p × share of positive windows. It is **not** a probability.

## 9. Anomaly detection (Phase 7): selected on validation, then frozen

* **Reference:** 2,186 training "background" windows (Pod.Cast SRKW-free + humpback-recording gaps; the gaps
  are not verified call-free).
* **Detector:** kNN, k = 20, Euclidean on standardised Perch embeddings; score = distance to the 20th
  neighbour. kNN, Isolation Forest, class-agnostic Mahalanobis, PCA reconstruction, an MLP autoencoder and an
  ensemble were compared; all scored 0.938-0.950 on the primary validation metric.
* **Threshold:** 97.5th percentile of validation background scores (53.16).
* **Anomaly events:** runs of ≥ 2 flagged windows.
* **Amendment 1** (validation only, before test): discard near-ties that flag more than 5 % of other-chain
  background.
* Anomaly ≠ species. It measures distance from the training background.

## 10. Explainable AI (Phase 8, audited)

* **Perch-CAM:** Perch's embedding is the exact mean of its 16 × 4 spatial grid, and the head is linear, so
  the logit decomposes exactly over cells. CAM is complete but poorly localised in frequency.
* **STFT occlusion** (primary): mask a 0.3125 s × 1/8-mel-band cell in the STFT of the 32 kHz input, inverse
  STFT, and rerun the complete pipeline. **Local-mean fill**: the noise-floor fill was found to create SRKW
  evidence in the audit.
* **Faithfulness:** deletion up to 25 % of cells vs random order, recording-clustered bootstrap; head
  randomisation; stability to 30 dB noise.
* Integrated Gradients was applied only to AST: Perch is not differentiable.
* Attribution shows model influence, not biological cause.

## 11. Evaluation methodology

* Recording-group splits; train for fitting, validation for every choice, test once per phase with frozen,
  hashed configurations.
* Metrics:
  * windows: PR-AUC, ROC-AUC, macro F1, ECE, Brier, confusion matrix;
  * open set: AUROC, AUPR, false rejection;
  * events: precision, recall, F1 at IoU thresholds, boundary errors, FP/h;
  * anomaly: AUROC and flag rates;
  * XAI: deletion, randomisation and stability.
* CIs by group bootstrap.
* Exploratory data (sperm whale, MBARI) gets descriptive statistics only.
* Phase 10 recomputed the headline metrics from saved predictions; all matched
  (`docs/PHASE10_METRIC_REPRODUCIBILITY.md`).
