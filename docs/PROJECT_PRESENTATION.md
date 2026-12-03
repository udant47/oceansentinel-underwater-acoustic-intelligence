# OceanSentinel: presentation and interview material

All numbers are verified project results (`docs/PHASE10_METRIC_REPRODUCIBILITY.md`). Where something is not
implemented, the answer says so.

## 1. Elevator pitch (about 30 s)

OceanSentinel analyses underwater recordings to find Southern Resident killer-whale calls. It uses Google's
pretrained Perch model to turn each 5-second window into an embedding. A small calibrated classifier
detects calls, a nearest-neighbour check rejects sounds it was not trained on, and windows are merged into
timed events. A separate detector flags unusual audio against background. Explanations show which
time-frequency regions drove each decision. Everything is in a Streamlit dashboard, evaluated on
recording-grouped held-out data with frozen, hash-verified settings. On held-out test windows it reaches a
PR-AUC of 0.92.

## 2. One-minute explanation

The data is 113 public recordings (8.4 h) from the Orcasound hydrophone and MBARI, with human-verified call
annotations.
* **Splits:** made by recording session to prevent leakage.
* **Backbones:** I compared three pretrained backbones (Perch 2.0, PANNs, AST) with linear probes and chose
  Perch.
* **Classifier:** a logistic-regression head with temperature scaling detects SRKW calls per window: test
  PR-AUC 0.918, macro F1 0.860.
* **Open set:** a kNN distance to the training data marks windows as unfamiliar; it rejected 86 % of humpback
  call windows, a class the classifier never saw (AUROC 0.955).
* **Events:** windows on a 1-second hop become events, with boundaries within about 2 s.
* **Anomaly:** a second kNN against background scores anomalies.
* **Explanations:** occlusion, validated by deletion tests.

The dashboard lets you listen to events, inspect spectrograms, look up an anomaly's nearest training
examples, compute explanations on demand, and export CSV/PDF reports. The limits are documented: one site,
SRKW only, thresholds that drift across recording days.

## 3. Five-minute technical explanation

* **Problem.** Find SRKW calls in long recordings, know when the input is out of scope, and justify
  decisions. Labels are scarce (two SRKW days), and recordings are highly correlated within a session.
* **Data.**
  * Orcasound Pod.Cast (SRKW calls), humpback Raven annotations, vessel passages, sperm-whale clips
    (unverified), MBARI (unlabelled).
  * Manifest with sha256, licence (CC BY-NC-SA / CC BY), site and date.
  * Near-duplicates merged by cross-correlation.
  * 47 recording groups split into train, val and test, plus exploratory sets. Phase 10 verified zero
    leakage across 77k window rows and 14 embedding stores.
* **Preprocessing.** A per-recording channel rule chosen by measurement; polyphase resampling once per
  recording; QC reported but not used to drop windows. A Perch-specific normalisation matches how Perch is
  used officially.
* **Models.**
  * Perch 2.0 (TensorFlow, 1536-d) in its own environment; PANNs CNN14 and AST (PyTorch) as benchmarks. No
    backbone was fine-tuned.
  * The SRKW head is StandardScaler + L2 logistic regression. It was selected by a pre-written protocol:
    train-only grouped CV, PR-AUC, an adoption margin, and simplicity tie-breaks. Validation was used once
    and test once.
  * Temperature scaling (T = 1.60) for calibration.
* **Pipeline.**
  * Open set: cosine kNN-1 distance to training windows with a validation-derived threshold, plus a
    low-confidence band, giving four window states.
  * Events: run-based segmentation chosen on validation (≥ 3 positives, 2 s boundary shrink), evaluated by
    one-to-one IoU matching against annotated bouts.
  * Anomaly: kNN-20 Euclidean to 2,186 background windows, threshold at the 97.5th percentile of validation
    background.
* **Explainability.**
  * Perch has no gradients (jax2tf), so I used occlusion through the full pipeline. Perch's embedding is the
    mean of a 16 × 4 grid, which gives an exact CAM decomposition.
  * An audit found that noise-floor masking itself created SRKW evidence, so the method switched to
    local-mean masking and faithfulness is measured only up to 25 % masking.
  * Result: deleting the top 12.5 % of cells drops p from 0.99 to 0.02 (random: 0.97).
* **Dashboard.**
  * Streamlit with eight pages.
  * A subprocess bridge runs Perch for uploads and on-demand explanations; a frozen-pipeline adapter applies
    the same heads and thresholds as evaluation.
  * Reproduced stored predictions on six recordings, including a 47-minute file.
  * CSV/PDF reports; 351 tests.
* **Evaluation and limitations.**
  * Test event F1 0.426 at IoU 0.3.
  * The classifier's FPR rose from 0.02 (val) to 0.12 (test), and the anomaly threshold also drifted: one
    site and few days means thresholds need recalibration per deployment.
  * Humpback calls are the main confusion.

## 4. Technical contribution

None of the components is new: Perch, PANNs, AST, kNN out-of-distribution scoring, CAM, occlusion and
Streamlit are established. The contribution is engineering and evaluation discipline:
* An end-to-end, reproducible underwater acoustic workflow: data with checksums and licences, grouped splits,
  pretrained embeddings, calibrated detection, open-set rejection, event timing, anomaly scoring and audited
  explanations. Every stage is frozen and hash-verified before test.
* Clean separation of TensorFlow and PyTorch with a file-based contract, and a dashboard that re-runs the
  *same* frozen pipeline on uploads, verified to reproduce stored outputs.
* Honest measurement:
  * pre-registered protocols, single test runs, recording-clustered confidence intervals;
  * a self-audit that caught and corrected a misleading XAI masking method;
  * a release audit that recomputed every headline metric.

## 5. Interview questions and answers

1. **What exactly does the classifier predict?** Whether a 5 s window contains an SRKW call
   (SRKW vs not-SRKW). Not-SRKW is SRKW-free time from the same recordings, not one species. There is no
   multi-class species model.
2. **Why use pretrained embeddings instead of training a CNN?** There are about 2 SRKW days and 1,000
   annotated calls, too little to train a deep audio model without overfitting to recording identity. Frozen
   Perch embeddings plus a linear head gave PR-AUC 0.90 on validation and 0.92 on test, cheaply and
   reproducibly.
3. **Why Perch over PANNs and AST?** In Phase 4A Perch gave the strongest probes under recording-group CV.
   Phase 7 also showed Perch embeddings separated activity from background better (validation 0.942 vs 0.896
   for AST) and are invariant to gain changes.
4. **What is Perch?** Google's bioacoustics model (Perch 2.0), trained mainly on birds and other taxa. It takes
   5 s at 32 kHz and outputs a 1536-d embedding, a 16 × 4 spatial embedding and species logits. Here it runs as
   a CPU TensorFlow SavedModel; its own species head did not recognise these whales zero-shot.
5. **PANNs vs AST?** PANNs CNN14 is a CNN over 64-bin log-mel trained on AudioSet (2048-d embedding). AST is a
   Vision-Transformer over 128-bin Kaldi fbanks (768-d). Both were benchmarks; AST was also used for
   Integrated Gradients because it is differentiable.
6. **What is transfer learning here?** Reusing a backbone trained on other audio (birds, AudioSet) as a fixed
   feature extractor, and training only a small head on our labels. No backbone weights were changed.
7. **What is a log-mel spectrogram and where is it used?** STFT power mapped to a mel-spaced filterbank, then
   log-compressed. Perch and PANNs compute it internally; the dashboard shows one for display. I measured
   Perch's mel axis (60-16,000 Hz) with pure tones to align explanation maps.
8. **Why 5 s windows with 1 s hop?** 5 s is Perch's native input. A 1 s hop gives 1 s timing resolution for
   events, at 5 times the compute; training used a 2.5 s hop to limit near-duplicate windows. Overlap means
   event times come from window timestamps, never from summed durations.
9. **How did you prevent data leakage?** Splits by recording group (session) with near-duplicates merged; test
   embeddings can only be loaded with an explicit flag, used only in final-test stages; validation for every
   selection. Phase 10 verified 0 groups in two splits and 0 windows with a split different from their
   recording.
10. **What leakage risk remains?** SRKW recording *days* appear in train, val and test (splits are by session,
    not day), so day-level independence is not established. It is documented.
11. **How did you handle class imbalance?** A balanced class weight in the logistic regression, and PR-AUC as
    the primary metric (imbalance-aware). Negatives are task-specific (verified SRKW-free time), and uncertain
    regions are never used as negatives.
12. **How was the threshold chosen?** 0.5 on the temperature-scaled probability. Phase 4B compared threshold
    policies on train out-of-fold predictions; 0.5 was kept for simplicity because it was within the noise
    margin. Test was never used.
13. **What is temperature scaling and why?** Dividing logits by T (1.60, fitted on train OOF) to calibrate
    probabilities without changing the ranking. Test ECE is 0.080.
14. **What is open-set recognition and how is it done here?** Deciding that an input is outside the known
    classes. We use the cosine distance to the nearest training window (kNN-1); above 0.640 (95 % of known
    validation windows accepted) the window is "potentially unfamiliar".
15. **Why not max-softmax or energy?** For a binary logistic head both are monotone in the logit, so they only
    measure "SRKW-ness". Humpback calls got confident SRKW scores, and those baselines scored below chance.
16. **How was open set evaluated?** Humpback calls are a verified class the classifier never saw. Test AUROC
    0.955; 86 % rejected; 8.8 % of known windows falsely rejected. A chain-matched copy controlled for the
    recording-equipment difference.
17. **Difference between unfamiliarity and anomaly?** Unfamiliarity is the distance to the *classifier's
    training data* (SRKW task). Anomaly is the distance to *background* windows. An SRKW call is familiar but
    anomalous; vessel noise can be both.
18. **How does event segmentation work?** Consecutive `known_positive` windows form runs; runs need ≥ 3
    positives; low-confidence edges can extend but not start them; unfamiliar windows break them; both ends
    shrink by 2 s to window centres. Parameters were chosen on validation from 108 configurations.
19. **How are events evaluated?** Annotated calls are merged into bouts (gap < 2 s) and matched one-to-one to
    events (Hungarian on IoU) at IoU 0.1/0.3/0.5. Test F1 is 0.426 at IoU 0.3 and 0.574 at IoU 0.1; median
    onset and offset errors are about 1.7 s.
20. **Why is call-level F1 low?** A 1.5 s call cannot be localised with 5 s windows. That is a resolution limit,
    not a bug; finer resolution is future work.
21. **How does the anomaly detector work and why kNN?** The score is the Euclidean distance to the 20th-nearest
    of 2,186 standardised background embeddings. kNN, Isolation Forest, Mahalanobis, PCA reconstruction and an
    autoencoder all scored 0.938-0.950; kNN was simplest, fast, and gives example-based explanations.
22. **Does an anomaly mean a new species?** No. It means far from the training background. MBARI recordings
    are anomalous mainly because their 16 kHz recording chain is absent from the baseline.
23. **Why does the anomaly threshold not transfer?** On validation 2.6 % of background windows were flagged,
    on test 12 %, with a different recording day and conditions. Thresholds should be recalibrated per
    deployment on known background.
24. **Why not Grad-CAM or Integrated Gradients on Perch?** The SavedModel is jax2tf-converted without
    gradients, which I verified. I used occlusion, and an exact CAM: the embedding is the mean of the
    16 × 4 spatial grid and the head is linear. IG was done only on AST.
25. **How does occlusion work and how do you know it is faithful?** Mask a 0.31 s × 1/8-mel cell in the STFT,
    inverse STFT, and rerun the full pipeline; the logit drop is the cell's importance. Deleting the top
    12.5 % of cells drops median p from 0.99 to 0.019 (random 0.97); paired drop 0.74 (CI 0.64-0.80 over 18
    recordings). Head randomisation destroys the map (Spearman 0.08).
26. **What went wrong in the XAI, and how was it fixed?** The noise-floor fill created SRKW-like evidence:
    random masking pushed background windows from p 0.02 to 0.48. I switched to local-mean fill, limited
    deletion tests to 25 %, declared insertion tests uninformative, and documented it.
27. **What did explanations reveal about errors?** SRKW detections rely mainly on 2.9-4.5 kHz. Humpback false
    alarms use the same band more weakly, and their evidence is barely concentrated on the call. Accepted
    humpback confusions sit just under the unfamiliarity threshold. These are hypotheses, not biological
    proof.
28. **How do TensorFlow and PyTorch coexist?** Two virtual environments that share only the framework-free
    package and files (HDF5 embeddings, npz). The dashboard runs Perch through a subprocess worker with a
    timeout and a JSON result.
29. **How do you know the dashboard's upload path is correct?** Phase 10 re-embedded six stored recordings
    (including 47 min) through the worker and frozen pipeline. Windows, event intervals, states and anomaly
    flags matched stored outputs (|Δp| ≤ 0.024 except at boundaries; stored embeddings are float16).
30. **Why Streamlit?** A local, single-user research tool needed interactive charts, audio playback and file
    upload quickly, in Python, next to the ML code. Plotly handles zoomable timelines; caching (`cache_data`,
    `cache_resource`) avoids reloading models and data.
31. **What performance optimisations matter?**
    * Audio is read by seek for the requested span only.
    * Embeddings are queried one row at a time from HDF5.
    * Model and reference loading is cached; caches are bounded.
    * Explanations are computed on demand and cached (about 21 s once, then 2 ms).
    * Data load takes about 1 s; a 47-minute file embeds in 254 s.
32. **How is reproducibility ensured?**
    * Seeds; checksums for data and checkpoints.
    * Frozen JSON configs with SHA-256, verified before test.
    * Single test runs; a pre-registered protocol for each phase.
    * A Phase 10 script recomputes every headline metric and integrity check.
33. **What are the main dataset limitations?** One site, two SRKW days, humpback one day per split,
    unverified sperm-whale clips, unlabelled MBARI, and humpback gaps that are not verified call-free. Hence
    no cross-site claims and wide confidence intervals.
34. **Can it monitor a live hydrophone?** Not today. It analyses files. Live use would need streaming input, a
    resident Perch worker, an event state machine, alerting and per-deployment threshold calibration
    (`docs/LIMITATIONS_AND_FUTURE_WORK.md`).
35. **Can it detect humpbacks or vessels?** No deployed detector. Humpback and vessels appear only as human
    annotations. Phase 4A probes exist as baselines, but deploying them needs exhaustive negatives and their
    own evaluation.

## 6. Resume and profile text

* **Title:** OceanSentinel: Underwater Acoustic Intelligence with Pretrained Audio Embeddings
* **Bullets:**
  * Built an end-to-end SRKW (killer-whale) call detection pipeline on 113 hydrophone recordings using frozen
    Perch 2.0 embeddings and a calibrated logistic head. Held-out test PR-AUC 0.918 and macro F1 0.860 with
    recording-grouped, leakage-checked splits.
  * Added open-set rejection (kNN distance; AUROC 0.955 on an unseen call type), event segmentation with
    IoU-matched evaluation, and kNN anomaly scoring. Every component was frozen and hash-verified before a
    single test run, and all headline metrics were independently reproduced.
  * Delivered an 8-page Streamlit dashboard with a TensorFlow/PyTorch subprocess bridge, on-demand occlusion
    explanations (validated by deletion tests; audited and corrected a masking artefact) and CSV/PDF
    reports, backed by 350+ automated tests.
* **LinkedIn:** OceanSentinel is a research prototype for analysing underwater recordings. It uses Google's
  Perch bioacoustics model to embed 5-second windows of public Orcasound and MBARI audio, then detects
  Southern Resident killer-whale calls with a calibrated classifier (test PR-AUC 0.92). It rejects unfamiliar
  sounds, times events, flags anomalous audio, and explains decisions with validated occlusion maps, all in
  a Streamlit dashboard. The focus was rigorous evaluation: grouped splits, pre-registered protocols, single
  test runs, a self-audit that fixed a misleading explanation method, and a final release audit that
  reproduced every reported metric. Limitations (one site, SRKW only) are documented.
* **GitHub description:** Underwater acoustic analysis: Perch embeddings, SRKW call detection, open-set
  rejection, event timing, kNN anomaly scoring, audited XAI and a Streamlit dashboard. Research prototype;
  archived recordings, not live monitoring.
