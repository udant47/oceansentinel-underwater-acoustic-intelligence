# OceanSentinel: Final Project Report

An AI-powered underwater acoustic intelligence system for archived hydrophone recordings.
Date: 2026-12-03 (Phase 10 release). Every number in this report comes from saved outputs that were
recomputed in Phase 10 (`docs/PHASE10_METRIC_REPRODUCIBILITY.md`), unless marked otherwise.

## 1. Abstract

OceanSentinel detects Southern Resident killer-whale (SRKW) calls in underwater recordings and puts that
detection inside a workflow that also handles unfamiliar sounds, timing, anomalies and explanations.

* **Data:** 113 public recordings (8.44 h) from the Orcasound hydrophone network and MBARI, with
  recording-group splits.
* **Method:** pretrained Perch 2.0 embeddings feed a temperature-calibrated logistic-regression head.
* **Classifier (held-out test):** PR-AUC 0.918, ROC-AUC 0.919, macro F1 0.860.
* **Open set:** a kNN-distance check rejects 86 % of humpback call windows, a class never seen in training
  (AUROC 0.955).
* **Events:** rule-based segmentation turns 1 s-hop windows into events (bout F1 0.426 at IoU 0.3).
* **Anomaly:** a kNN scorer separates SRKW activity from background (AUROC 0.909). Its threshold does not
  transfer across recording days.
* **Explanations:** occlusion explanations are validated by deletion tests (median p 0.99 → 0.019 vs 0.97
  for random deletion).
* **Dashboard:** an eight-page Streamlit dashboard re-runs the same frozen pipeline on uploads; this was
  verified to reproduce stored outputs.
* **Process:** each component was frozen and hash-verified before a single test run, and a final audit
  reproduced every headline metric.
* **Main limitations:** a single site, SRKW-only detection and day-dependent thresholds.

## 2. Introduction

Passive acoustic monitoring produces long recordings in which whale calls are rare and mixed with vessel
noise, other species and changing conditions. Manual review does not scale. Automatic detectors are useful
only if their results are honest about scope (what the model knows), timing (when a call happens) and
evidence (why it decided). OceanSentinel is a ten-phase applied deep-learning project that builds and audits
such a workflow on public data.

## 3. Problem statement

Given an underwater recording:
1. Find the time intervals containing SRKW calls.
2. Mark audio that lies outside the classifier's experience.
3. Flag audio that is unusual relative to background.
4. Explain the evidence for a detection.

All of this must use data splits that prevent leakage and claims that do not exceed the evidence.

## 4. Objectives

| Objective | Status |
|---|---|
| Curated, licensed, checksummed dataset with grouped splits | done (Phases 1, 10B) |
| Backbone comparison (Perch, PANNs, AST) | done (Phases 3, 4A) |
| Calibrated SRKW window detector | done (Phases 4B, 5) |
| Open-set rejection | done (Phase 5) |
| Event segmentation with time-aware evaluation | done (Phase 6) |
| Anomaly detection vs background | done (Phase 7) |
| Faithful explanations | done and audited (Phase 8) |
| Interactive dashboard and reports | done (Phase 9) |
| Final audit and reproducibility | done (Phase 10) |

## 5. Technical background

* **Pretrained audio embeddings.**
  * Perch (Google; bird-focused bioacoustics model, see Ghani et al. 2023 for Perch v1).
  * PANNs CNN14 (Kong et al. 2020; AudioSet CNN on log-mel).
  * AST (Gong et al. 2021; Vision-Transformer on fbanks).

  Frozen embeddings with a linear head ("linear probing") transfer to new bioacoustic tasks with few labels.
* **Out-of-distribution detection.**
  * Maximum softmax probability (Hendrycks & Gimpel 2017).
  * Energy (Liu et al. 2020).
  * Mahalanobis distance (Lee et al. 2018).
  * Deep k-nearest-neighbour distance (Sun et al. 2022).
* **Calibration:** temperature scaling (Guo et al. 2017).
* **Anomaly detection:** kNN distance, Isolation Forest (Liu, Ting & Zhou 2008), shrinkage covariance
  (Ledoit & Wolf 2004).
* **Explainability:**
  * Class activation maps (Zhou et al. 2016).
  * Occlusion (Zeiler & Fergus 2014).
  * Integrated Gradients (Sundararajan et al. 2017).
  * Grad-CAM (Selvaraju et al. 2017; not applicable to Perch).
  * Deletion and insertion metrics (Petsiuk et al. 2018).
  * Sanity checks by randomisation (Adebayo et al. 2018).

## 6. Dataset

| Split | Recordings | Hours | Content | Groups |
|---|---|---|---|---|
| train | 54 | 4.18 | Pod.Cast 37, humpback 5, vessels 12 | 22 |
| val | 26 | 1.12 | Pod.Cast 22, humpback 1, vessels 3 | 7 |
| test | 23 | 1.29 | Pod.Cast 20, humpback 1, vessels 2 | 8 |
| unknown_eval | 2 | 0.52 | sperm whale (unverified) | 2 |
| unlabeled | 8 | 1.33 | MBARI (unlabelled) | 8 |

**Annotations:**
* 2,466 human-verified events: SRKW 965, humpback 1,501.
* 118 uncertain or excluded.
* 27 recording-level weak labels (vessels, sperm, MBARI).

**Licences:** Orcasound CC BY-NC-SA 4.0 (non-commercial); MBARI CC BY 4.0.

**Integrity (Phase 10B):**
* all files present and readable; sha256 matches for all 113;
* 0 groups shared between splits; 0 split mismatches across 77,420 window rows and 14 embedding stores.

**Limitations:**
* one labelled site;
* SRKW from two days, shared across splits (sessions differ);
* humpback one day per split;
* humpback gaps are not verified call-free.

## 7. System architecture

See `docs/ARCHITECTURE.md` (Mermaid diagrams).

* **Two environments.** `.venv-tf` runs Perch (TensorFlow 2.22, CPU). `.venv` runs everything else
  (PyTorch, scikit-learn, Streamlit). They exchange HDF5 embeddings and `.npz` results.
* **Dashboard and Perch.** The dashboard calls a Perch worker by subprocess for uploads and explanations. It
  then applies the frozen heads and thresholds in-process (`FrozenPipeline`).

## 8. Methodology

See `docs/METHODOLOGY.md`. Key points:
* per-recording channel rule and polyphase resampling;
* 5 s windows (2.5 s hop for training, 1 s for inference);
* label policy lp1.0: task-specific negatives, uncertain regions excluded;
* pre-registered protocols per phase; selection on validation; test once with frozen, hashed configs.

## 9. Model implementation (classifier)

* **Backbone:** Perch 2.0 CPU SavedModel, 1536-d embedding (pretrained, frozen).
* **Head:** StandardScaler + L2 logistic regression (C = 1, balanced), trained on train windows. It was
  selected over linear SVM, ridge, LDA, an MLP and Optuna-tuned variants by grouped CV with an adoption
  margin.
* **Calibration:** temperature T = 1.60 (train OOF); threshold 0.5.

| SRKW vs not-SRKW (window level) | Validation | Test |
|---|---|---|
| Windows (SRKW / not-SRKW) | 509 (205 / 304) | 464 (207 / 257) |
| PR-AUC / ROC-AUC | 0.899 / 0.888 | 0.918 / 0.919 |
| Accuracy / macro F1 | 0.866 / 0.853 | 0.862 / 0.860 |
| SRKW precision / recall | 0.960 / 0.698 | 0.849 / 0.841 |
| not-SRKW precision / recall | 0.828 / 0.980 | 0.873 / 0.879 |
| FPR | 0.020 | 0.121 |
| ECE / Brier | 0.100 / 0.116 | 0.080 / 0.108 |
| Confusion [TN, FP, FN, TP] | [298, 6, 62, 143] | [226, 31, 33, 174] |

## 10. Open-set recognition

* **Score:** cosine kNN-1 distance to 1,478 training Pod.Cast windows.
* **Threshold:** 0.640, the 95 % acceptance point on known validation windows.
* **Low-confidence band:** 0.5 ± 0.2225.
* **Rejected alternatives:** max-softmax and energy scored below chance on humpback calls, because they rank
  "SRKW-ness" for a binary head.

| Test (humpback calls = unknown, 501; known windows, 464) | Value |
|---|---|
| AUROC / AUPR (unknown) | 0.955 / 0.945 |
| Unknown recall at the threshold | 0.858 |
| Known false rejection | 0.088 |

## 11. Event detection

**Segmentation:**
* runs of ≥ 3 `known_positive` windows (1 s hop);
* low-confidence edges can extend events, unfamiliar windows break them;
* 2 s boundary shrink;
* chosen on validation from 108 configurations.

**Ground truth:** verified SRKW calls merged into bouts (gap 2 s); one-to-one IoU matching.

| Bouts | Validation (66 bouts, 0.37 h) | Test (53 bouts, 0.34 h) |
|---|---|---|
| F1 at IoU 0.1 / 0.3 / 0.5 | 0.660 / 0.563 / 0.330 | 0.574 / 0.426 / 0.170 |
| Precision / recall at IoU 0.3 | 0.784 / 0.439 | 0.488 / 0.377 |
| FP per annotated hour at IoU 0.3 | 21.4 | 61.7 |
| Mean IoU of matches | 0.52 | 0.49 |

* Median onset and offset errors on test are about 1.7 s.
* Phase 8 explanations show the common error sources:
  * runs shorter than three windows;
  * unfamiliar windows splitting events;
  * merged bouts.
* On test, 16 SRKW events fell on the humpback recording and 2 on a vessel recording. These are presumed
  false alarms.

## 12. Anomaly detection

* **Detector:** kNN-20 Euclidean on standardised Perch embeddings.
* **Reference:** 2,186 background windows (Pod.Cast SRKW-free time plus humpback-recording gaps).
* **Threshold:** 53.16, the 97.5th percentile of validation background.
* **Comparison:** five detector families scored within 0.94-0.95 on validation. A documented amendment
  (validation only) avoided a detector that only recognised the recording chain.

| | Validation | Test |
|---|---|---|
| AUROC SRKW call vs background | 0.895 | 0.909 |
| AUROC humpback call vs humpback gap | 0.988 | 0.877 |
| Background windows flagged at threshold | 0.026 | 0.121 |

* Anomalies are not species. MBARI audio is anomalous mainly because of its recording chain, and sperm-whale
  findings are exploratory.

## 13. Explainable AI

* **Perch-CAM.** Perch's embedding equals the mean of its 16 × 4 spatial grid (verified), so CAM decomposes
  the logit exactly. CAM is faithful to the head but poorly localised in frequency.
* **Primary method:** STFT occlusion through the full pipeline, local-mean fill.
* **Audit finding.** The Phase 8 audit found that noise-floor masking created SRKW-like evidence on background
  windows (median p 0.02 → 0.48). The method was corrected, and faithfulness is measured only up to 25 %
  deletion.

| Deletion test (48 positive windows, 18 recordings) | Value |
|---|---|
| Median p after deleting the top 12.5 % of cells (occlusion) | 0.019 |
| Median p after deleting a random 12.5 % | 0.971 |
| Mean paired drop vs random (recording-clustered 95 % CI) | 0.74 (0.64-0.80) |
| Head randomisation (Spearman vs original map) | 0.08 (occlusion), 0.33 (CAM) |
| Stability under 30 dB noise (Spearman) | 0.92 (occlusion), 0.99 (CAM) |

* **Humpback confusions.** SRKW detections and humpback confusions both rely on 2.9-4.5 kHz. Accepted
  confusions sit just under the unfamiliarity threshold (82 of 104 within 0.05). These are hypotheses about
  model behaviour, not biology.
* **Integrated Gradients** was applied only to AST, which is differentiable (completeness error 0.02 %).

## 14. Dashboard

Eight pages: Overview, Recordings (incl. upload), Acoustic Timeline, Event Explorer, Anomaly Detection,
Explainable AI, Analytics, Reports. Screenshots are in `docs/images/`.

**Data sources:**
* stored Phase 6/7/8 outputs;
* uploads go through the Perch worker and `FrozenPipeline`.

**Phase 10C verified** six recordings, including a 47-minute file (2,816 windows):
* identical window counts, timestamps and event counts;
* states agree on ≥ 99.8 % of windows;
* |Δp| ≤ 0.024 except at decision boundaries, because stored embeddings are float16.

**Upload validation** rejects corrupt, empty, unsupported and too-short files. A security fix in Phase 10
hardened upload file names (`docs/PHASE10_SECURITY_AND_RELIABILITY_REPORT.md`).

## 15. Experimental setup

* **Hardware:** Windows 11 laptop, Ryzen 5 7535HS, 15 GB RAM, RTX 4050 6 GB. Perch runs on CPU; AST and PANNs
  on GPU.
* **Software:** Python 3.11.9; TensorFlow 2.22; PyTorch 2.14 (CUDA 12.6); scikit-learn 1.9.1; Streamlit
  1.52.2.
* **Protocols:** `docs/training/OPTIMIZATION_PROTOCOL.md`, `docs/openset/PROTOCOL.md`,
  `docs/anomaly/PROTOCOL.md`.
* **Frozen configs:** `outputs/reports/phase6/frozen_event_config.json`,
  `outputs/reports/phase7/frozen_anomaly_config.json`.

## 16. Evaluation results (summary)

| Component | Metric | Validation | Test |
|---|---|---|---|
| Classifier | PR-AUC / macro F1 | 0.899 / 0.853 | 0.918 / 0.860 |
| Open set | AUROC (humpback unknown) | - | 0.955 |
| Events | bout F1 at IoU 0.3 | 0.563 | 0.426 |
| Anomaly | primary (mean of 2 AUROCs) | 0.942 | 0.893 |
| XAI | median p after top-12.5 % deletion | 0.019 (val+test examples) | |

**Tests:**
* `.venv`: 351 passed, 2 skipped, 0 failed.
* `.venv-tf`: 153 passed, 6 skipped, 0 failed. This includes the Perch embedding test that is skipped in
  `.venv`.

## 17. Performance

From `docs/PHASE10_PERFORMANCE_REPORT.md`:
* server start 3.5 s; data load 1.0 s; pages 0.1-3.3 s;
* Perch about 11 windows/s on CPU (47 minutes in 254 s);
* 20-NN query 6.5 ms; on-demand explanation 22.8 s (cached 2 ms); PDF 3.9 s.

## 18. Storage

From `docs/PHASE10_STORAGE_AND_DEPENDENCY_REPORT.md`:
* Project data about 3.4 GB (3.16 GiB): audio 2.08 GB, checkpoints 1.08 GB, embeddings 0.18 GB, outputs
  0.05 GB.
* Environments about 7.4 GB (6.90 GiB), so the folder total is about 10.8 GB (10.07 GiB). That is above the
  10 GB operational limit.
* No duplicate files. Cleanup candidates are listed for your approval; nothing was deleted.

## 19. Limitations

See `docs/LIMITATIONS_AND_FUTURE_WORK.md`.
* SRKW-only detection; no humpback or vessel detector.
* Single site; two SRKW days.
* Thresholds drift across days.
* Humpback confusion.
* About ±2 s boundaries.
* Non-calibrated event and anomaly scores.
* XAI masking artefacts reduced, not removed.
* No live monitoring; AST not used for uploads.
* No git history yet.

## 20. Future work

* Humpback hard negatives and multi-day training.
* Multi-site annotated validation (leave-one-site-out).
* Finer temporal resolution.
* Per-deployment threshold recalibration.
* A resident Perch worker and streaming input for monitoring.
* Better occlusion baselines.

## 21. Conclusion

OceanSentinel shows that frozen pretrained bioacoustic embeddings with simple, well-evaluated components can
detect SRKW calls in held-out recordings (test PR-AUC 0.92), recognise out-of-scope sounds and expose their
evidence. Integrating them gives a usable, reproducible tool. The audits matter as much as the models:
* single test runs;
* a corrected explanation method;
* a release audit that recomputed every number.

The main open problems are generalisation beyond one site and stable thresholds across recording
conditions.

## 22. References

* Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., Kim, B. (2018). Sanity Checks for Saliency
  Maps. NeurIPS.
* Ghani, B., Denton, T., Kahl, S., Klinck, H. (2023). Global birdsong embeddings enable superior transfer
  learning for bioacoustic classification. Scientific Reports 13.
* Gong, Y., Chung, Y.-A., Glass, J. (2021). AST: Audio Spectrogram Transformer. Interspeech.
* Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML.
* Hendrycks, D., Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples
  in Neural Networks. ICLR.
* Kong, Q., Cao, Y., Iqbal, T., Wang, Y., Wang, W., Plumbley, M. D. (2020). PANNs: Large-Scale Pretrained
  Audio Neural Networks for Audio Pattern Recognition. IEEE/ACM TASLP 28.
* Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices.
  Journal of Multivariate Analysis 88.
* Lee, K., Lee, K., Lee, H., Shin, J. (2018). A Simple Unified Framework for Detecting Out-of-Distribution
  Samples and Adversarial Attacks. NeurIPS.
* Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation Forest. ICDM.
* Liu, W., Wang, X., Owens, J., Li, Y. (2020). Energy-based Out-of-distribution Detection. NeurIPS.
* Petsiuk, V., Das, A., Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of Black-box
  Models. BMVC.
* Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization. ICCV.
* Sun, Y., Ming, Y., Zhu, X., Li, Y. (2022). Out-of-Distribution Detection with Deep Nearest Neighbors. ICML.
* Sundararajan, M., Taly, A., Yan, Q. (2017). Axiomatic Attribution for Deep Networks. ICML.
* Zeiler, M. D., Fergus, R. (2014). Visualizing and Understanding Convolutional Networks. ECCV.
* Zhou, B., Khosla, A., Lapedriza, A., Oliva, A., Torralba, A. (2016). Learning Deep Features for
  Discriminative Localization. CVPR.
* **Software and data:**
  * Perch 2.0 model (Kaggle `google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu`, Apache-2.0).
  * PANNs CNN14 checkpoint (Zenodo 3987831).
  * AST checkpoint (Hugging Face `MIT/ast-finetuned-audioset-10-10-0.4593`).
  * Orcasound open data (Pod.Cast and related sets, CC BY-NC-SA 4.0).
  * MBARI Pacific Sound (CC BY 4.0).
  * Streamlit, Plotly, scikit-learn, TensorFlow, PyTorch.
