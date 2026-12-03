# Limitations and future work

## 1. Current verified capabilities (Phase 10 evidence)

* Analyse archived or uploaded recordings (WAV, FLAC, OGG, AIFF; ≥ 16 kHz; 5 s to 3 h). For each 5 s window
  (1 s hop) produce:
  * p(SRKW);
  * an open-set state;
  * an anomaly score.

  From those it produces SRKW events, unfamiliar segments and anomaly events with recording-relative
  timestamps. The upload path reproduces stored predictions (Phase 10C).
* SRKW window detection on held-out test windows: PR-AUC 0.918, macro F1 0.860, recall 0.841, FPR 0.121
  (one site, two SRKW days).
* Rejection of an unseen call type (humpback) as unfamiliar: test AUROC 0.955; 86 % of humpback call windows
  rejected, 8.8 % of known windows falsely rejected.
* SRKW bout-level event detection: test F1 0.426 at IoU 0.3 (0.574 at IoU 0.1).
* Activity vs background anomaly scoring: test AUROC 0.909 for SRKW calls vs background.
* Explanations whose top cells demonstrably drive the score (deletion drop 0.74 vs random, CI 0.64-0.80).
* An eight-page dashboard with audio, spectrograms, timelines, neighbour lookup, on-demand explanations and
  CSV/PDF export.

## 2. Current limitations

1. **One deployed classifier: SRKW vs not-SRKW.** "Not-SRKW" is a mixture of background, vessels, other
   biology and noise, not a species.
2. **No humpback or vessel detector is deployed.** Humpback and vessels appear only as annotations. Phase 4A
   probes for them exist as baselines only.
3. **Single site.** All labelled audio is from Orcasound Lab; SRKW from two days, humpback one day per split.
   No cross-site or cross-season claim is possible.
4. **Day-level dependence:** SRKW recording days are shared across splits (grouped by session, not day).
5. **Threshold transfer:** the anomaly threshold flagged 2.6 % of validation background but 12 % on test. The
   classifier's FPR rose from 0.020 (val) to 0.121 (test).
6. **Humpback confusion:** humpback calls often score as SRKW. The open-set rule rejects most; 104 test windows
   (16 events) were accepted just under the threshold.
7. **Event resolution:** 5 s windows give boundaries about ±2 s; single calls (about 1.5 s) cannot be resolved
   (call-level F1 0.19 at IoU 0.3).
8. **Scores are not calibrated probabilities of correctness:** event score and anomaly score are rankings.
   The window p(SRKW) is temperature-calibrated on train OOF only.
9. **Unfamiliarity ≠ anomaly:** distance to the SRKW-task training data vs distance to background.
10. **XAI:** occlusion masks still introduce some artefacts (local-mean fill reduces, not removes); Perch-CAM
    is not a reliable frequency map; nothing here proves biological cause.
11. **Dashboard:**
    * predictions only for the 59 held-out recordings;
    * on-demand XAI takes about 20 s per window (CPU);
    * uploads use one channel rule;
    * lossy uploads (OGG) shift predictions (up to 0.22 in p in Phase 10);
    * AST is not available for uploads;
    * there is no live monitoring.
12. **Engineering:**
    * git history starts at the public-release commit (2026-12-03); Phases 0-10 were not version-controlled;
    * the environments total about 7.4 GB (decimal), pushing the folder over 10 GB;
    * Perch runs on CPU only on native Windows.

## 3. Unimplemented features (not available today)

* Real-time or streaming monitoring.
* Humpback, vessel or other-species detectors.
* Multi-site evaluation.
* Call-level (sub-second) localisation.
* AST or ensemble inference for uploads.
* Batch XAI over whole recordings.
* Multi-user deployment or authentication.

## 4. Research opportunities

* Hard-negative training with humpback calls from more days; recalibrate the unfamiliarity threshold where
  accepted confusions cluster just below it.
* Finer time resolution: Perch's 16-step spatial grid or a frame-level head inside detected events.
* Per-deployment threshold recalibration for the anomaly detector, using known background from each
  recording day.
* A less artefact-prone occlusion baseline (generative infill), and faithfulness evaluated on more
  recordings.

## 5. Requirements for real-time monitoring

1. A streaming audio source (hydrophone feed) with buffering.
2. Incremental windowing and an event state machine for open-ended streams.
3. Perch throughput: currently about 11 windows/s on CPU (1 s hop needs 1 window/s, so it is feasible), but
   the TensorFlow worker would have to stay resident instead of being restarted.
4. Alerting, logging, monitoring of drift in score distributions, and threshold recalibration per deployment.
5. Validation on continuous recordings with exhaustive annotation to measure false alarms per hour honestly.

## 6. Requirements for multi-site validation

* Annotated recordings from other hydrophones and sites, split by site (leave-one-site-out), with verified
  negatives.
* Recording-chain metadata (sample rate, hydrophone, gain) per site, to separate chain effects from biology.
* Re-estimating open-set and anomaly thresholds per site, or showing they transfer.

## 7. Requirements for additional species detection

* Verified event annotations with exhaustive negatives for each species. Humpback gaps are currently not
  verified call-free.
* A multi-class or one-vs-rest head trained and evaluated with the same grouped protocol; per-class
  thresholds and calibration.
* A new open-set reference covering every known class.
