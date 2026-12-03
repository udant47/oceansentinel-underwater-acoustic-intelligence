# Phase 7 Report: Anomaly Detection, Acoustic Novelty Analysis and Robustness

Date: 2026-12-02. Status: complete. Phase 8 not started.

## Summary

* **Selected detector (Perch).** kNN, k = 20, Euclidean, on standardised Perch embeddings. The reference
  (`extended_background`) is 2,186 training windows: Pod.Cast SRKW-free windows plus humpback-recording gaps.
  The threshold is the 97.5th percentile of validation background scores (53.16).
* **Validation.** AUROC 0.895 for SRKW calls vs background (group CI 0.83-0.91) and 0.988 for humpback calls
  vs humpback gaps. 2.6 % of background windows were flagged.
* **Test (single run with the frozen configuration).** AUROC 0.909 for SRKW calls vs background and 0.877 for
  humpback calls vs gaps; 90 % of verified call windows were detected. But **12 % of test background windows
  were flagged instead of the 2.5 % target**, and 34 % of humpback-recording gaps instead of 0.7 %. The
  threshold does not transfer across recording days.
* **The family of method barely matters.** Every Perch family (kNN, Mahalanobis, PCA reconstruction,
  Isolation Forest, autoencoder, ensemble) reached 0.938-0.950 on the primary validation metric. The baseline
  choice and the recording chain matter much more.
* **Humpback false alarms are call confusion, not anomalies.**
  * 13 of the 16 test SRKW events on humpback audio overlap annotated humpback calls; 82 of 104
    `known_positive` windows sit on calls.
  * The AST classifier also fires on all 16.
  * Their Phase 5 unfamiliarity (0.55-0.64) sits just under the 0.640 threshold.
  * The anomaly detector flags them as unusual, as it does real SRKW calls, so it cannot separate the two.
* **No anomaly-based filter was deployed.** Both candidate rules lowered validation event F1 (-0.084 and -0.058).
  Anomaly output is kept as an independent flag next to the original classifier output.
* **Protocol amendment.** The pre-registered selection rule picked a detector that flagged 95 % of
  humpback-recording gaps, so I added a false-alarm constraint on validation data before any test access
  (section C).

## A. Previous-phase integration (reused, not duplicated)

| Reused | From |
|---|---|
| `openset.scores.KNNDistance` (preprocessing), `openset.scores.Mahalanobis` (class-agnostic via one class) | Phase 5 |
| `openset.policy.RejectionPolicy` states, `outputs/models/phase5/openset_policy.joblib` | Phase 5 |
| `events.predictions.FrozenPredictor`, frozen classifier `outputs/models/phase4b/perch_srkw_selected.joblib` | Phase 4B/6 |
| `events.segmentation.segment_recording` (anomaly events), `events.matching.evaluate/merge_into_bouts` | Phase 6 |
| Phase 6 window predictions, SRKW events, unfamiliar segments (`outputs/phase6/...`) | Phase 6 |
| `train.data.load_dev / read_meta_only / TestSetAccessError`, `train.optimize.srkw_data` | Phase 4A/4B |
| `embed.extract._segments`, `embed.models.build_embedder`, `preprocess.adapters` | Phase 2/3 |
| `data.synthetic` generators and `mix_at_snr` | Phase 0 |
| Perch / AST HDF5 stores (`data/embeddings/{perch,ast}`), infer stores (`data/embeddings/infer/perch`) | Phase 3/6 |

New: `src/oceansentinel/anomaly/{detectors,baseline,evaluation,temporal,synthetic}.py`, `configs/anomaly.yaml`,
`scripts/phase7_run.py`, `scripts/phase7_synthetic_embed.py`, `docs/anomaly/PROTOCOL.md`,
`tests/test_phase7.py`. The pre-existing `anomaly/__init__.py` was an empty stub. No audio, labels, manifests
or splits were modified.

**Task separation** (`docs/anomaly/PROTOCOL.md` section 1):
* Classification answers "is this an SRKW call?"
* Open-set recognition answers "is this outside the classifier's known classes?"
* Anomaly detection answers "does this deviate from the background baseline?"

The metrics are reported separately and never pooled. An anomaly score is unusualness relative to a reference,
never a species.

## B. Dataset audit (`outputs/reports/phase7/dataset_eligibility.{json,md}`)

* All labelled audio comes from one hydrophone site (Orcasound Lab). There are three recording chains: Pod.Cast
  (20 kHz, 2017-09-27 and 2019-07-05), humpback and vessels (44.1 kHz, 2017 and 2021), and MBARI (16 kHz, another
  site, unlabelled). Every window passed QC (`qc_status = valid`); 244 carry the uncertain flag and are excluded.
* **There is no verified ambient-noise class.** The closest are Pod.Cast SRKW-negative windows (598 train, 304
  val). They are verified only for the absence of SRKW calls, can contain vessels or other sounds, and their
  loudness varies (train baseline RMS median -34.8 dBFS, 5-95 % -40.9 to -24.2 dBFS).
* Humpback-recording gaps (1,588 train, 687 val, 591 test) are unannotated, not verified call-free. The
  spectrogram figure shows one test SRKW event at 565 s with no annotation but a visible faint tonal sweep, so
  calls do exist in the gaps.
* Vessel windows carry recording-level labels only.
* Sperm-whale recordings (743 windows) are unverified and exploratory; Phase 5 found no Perch evidence of
  sperm whales. MBARI (1,912) is unlabelled. Neither enters any baseline, which the tests enforce.

| Baseline (train only) | Windows | Recordings / groups | Content |
|---|---|---|---|
| podcast_background | 598 | 37 / 10 | Pod.Cast SRKW-negative |
| extended_background (selected) | 2,186 | 42 / 11 | + humpback gaps (44.1 kHz chain) |
| extended_robust | 2,076 | | minus 5 % most isolated (LOO 5-NN) |
| extended_conditional | 2,186 | | one reference per chain |
| site_all | 5,648 | | all usable site windows incl. calls and vessels |

## C. Baseline construction and selection

Primary validation metric = mean of AUROC(SRKW-call vs Pod.Cast background) and AUROC(humpback call vs
humpback gap). Both comparisons stay within one recording chain. 756 runs (614 configurations including seeds
and AST) took 27.5 min on CPU.

| Perch: best per baseline | Primary | SRKW | HB within | HB call vs Pod.Cast bg | Vessel | HB gap vs Pod.Cast bg |
|---|---|---|---|---|---|---|
| podcast_background (Mahalanobis full, OAS) | 0.945 | 0.896 | 0.994 | 0.987 | 0.975 | **0.960** |
| extended_background (Mahalanobis full, OAS) | 0.948 | 0.906 | 0.991 | 0.971 | 0.905 | 0.549 |
| extended_robust (Mahalanobis full, OAS) | 0.950 | 0.908 | 0.991 | 0.972 | 0.907 | 0.557 |
| extended_conditional (Mahalanobis full) | 0.942 | 0.896 | 0.987 | 0.971 | 0.916 | 0.583 |
| site_all (kNN-20 Euclidean, raw) | 0.935 | 0.889 | 0.981 | 0.965 | **0.317** | 0.486 |

* A Pod.Cast-only baseline treats the whole 44.1 kHz chain as anomalous: humpback gaps vs background AUROC 0.96.
  It is detecting the recording chain, not unusual activity.
* Adding humpback gaps fixes that (0.55) at almost no cost.
* `site_all` absorbs vessels into "normal" (vessel AUROC 0.32), so vessel passages are no longer unusual.
* Robust trimming (+0.001) and per-chain baselines (-0.006) did not help measurably.

**Amendment 1 (validation only, before test).** The pre-registered rule chose kNN-5 cosine (raw) on
`podcast_background` (0.941, a near-tie). It flagged 95 % of validation humpback gaps, 100 % of vessel windows
and almost every sperm and MBARI window. Among the near-ties within 0.01 I therefore excluded candidates that
flag more than 5 % of humpback gaps, then applied the original simplicity order. The result is **kNN k = 20,
Euclidean, standardised, `extended_background`** (primary 0.942, 0.008 below the best; gap flag rate 0.7 %).
The original choice is kept in `phase7_results.json`.

## D. kNN results (Perch, validation)

* All 72 kNN configurations per baseline scored 0.90-0.945 on the primary metric.
* On `podcast_background`, cosine on raw embeddings works best (0.944). On extended baselines, standardised
  Euclidean works best (0.942).
* k between 5 and 20 changes the primary metric by less than 0.005; k = 1 is slightly worse. kth, mean and median
  aggregation are within 0.003 of each other.
* **Recording identity dominates neighbourhoods.** In the reference, 97.7 % of leave-one-out nearest neighbours
  come from the same recording (chance 14.5 %), and 99.95 % from the same group. On validation background,
  recording explains 26 % of score variance (eta²).
* **Loudness has a moderate effect.** Spearman rho between score and RMS is 0.29 on background and 0.65 on the
  sperm recordings.

## E. Isolation Forest results

* Best Perch: `extended_background`, PCA 128, primary **0.938 ± 0.005** over 5 seeds. Fit 6.8 s, scoring 120 ms per
  1,000 windows, 2.9 MB.
* Without PCA it is slightly lower. On the 1,536-D embeddings, PCA and seeds change results by about 0.01.
  contamination does not change the scores; it only moves sklearn's own threshold, which is not used.
* Isolation Forest is not better than kNN on Perch. On AST it is the best single family (0.896).

## F. Autoencoder results

* 1536-256-z-256-1536 MLP with dropout, weight decay and input noise, early-stopped on held-out training
  *groups*. Best: z = 64 on `extended_background`, primary **0.939 ± 0.002** (3 seeds), about 15 s to train
  on CPU.
* That is no better than linear PCA reconstruction (0.944, 0.6 s) or kNN.
* With roughly 2,000 reference windows and strong recording identity, the extra capacity buys nothing
  measurable. The **autoencoder is not justified** and is kept only as a documented negative result.

## G. Mahalanobis results

* The Phase 5 estimator, used with a single class. Full 1,536-D with OAS or Ledoit-Wolf shrinkage gives the
  best primary metric (0.948-0.950). PCA 128 gives 0.942, PCA 16-32 is clearly lower, and OAS and LW are
  identical within 0.001.
* It is the most expensive option: about 7.5 s per 1,000 windows and a 19 MB model. That and its 0.008 margin
  (inside the tie band) are why kNN was preferred.
* Ensemble (Mahalanobis + kNN, robust-standardised): 0.950, the same as Mahalanobis alone. No gain, not used.

## H. Backbone comparison (Perch vs AST)

| | Perch (kNN-20, extended) | AST (Isolation Forest, extended) |
|---|---|---|
| Val primary / SRKW / HB within | 0.942 / 0.895 / 0.988 | 0.896 / 0.805 / 0.987 |
| Val SRKW AUROC group CI | 0.83-0.91 | 0.44-0.82 |
| Test primary / SRKW / HB within | 0.893 / 0.909 / 0.877 | 0.798 / 0.759 / 0.838 |
| Test FPR on background at frozen threshold | 0.12 | 0.17 |
| Gain ±10 dB (synthetic) flag change | none (0.02 to 0.02) | 0.03 to 0.06-0.10 |
| Embedding storage per window | 3 KB (fp16) | 1.5 KB (fp16) |
| Synthetic embedding speed (this laptop) | 5.9 windows/s CPU | 8.5 windows/s GPU |

Perch is the better anomaly space: higher AUROC, a much narrower group CI, and invariance to level changes
because of its per-frame normalisation. AST windows are 10.24 s and there are about half as many, so the
comparison uses each backbone's own windows.

**Synthetic experiments** (validation carriers; not real-world ground truth; `synthetic_detection.png`).
Flag rates at the frozen thresholds, Perch:
* Clean background: 2 %.
* Injected FM whistle: 100 % even at -10 dB. Click train: 85 % at -10 dB and 100 % from 0 dB.
* Low upsweep: 42 % at -10 dB, 93 % at 0 dB, 100 % at 10 dB. Ship-like noise: 2 % at -10 dB, 54 % at 0 dB,
  100 % at 10 dB.
* Added white noise: 2-6 % at any SNR. Perch is robust to a raised noise floor.
* Band-limiting to 4 kHz: 90 %, a chain change. To 8 kHz: 4 %.
* **Classifier robustness.** Band-limiting SRKW windows to 4 kHz halves SRKW recall (positive rate 0.69 to 0.35).
  White noise at 0 dB lowers it to 0.53, and noise at ≥ 5 dB barely changes it.
* For AST, injected whistles and ship noise *raise* p(SRKW) on background (positive rate up to 0.85 and 0.78).
  The AST classifier is less specific.

## I. Humpback false-alarm investigation

Development data first (train and val humpback recordings, which the SRKW classifier never saw):
* The classifier gives p(SRKW) ≥ 0.5 on 52 % of train and 87 % of val humpback **call** windows, but on only 4 %
  and 1 % of the gaps.
* Phase 5 unfamiliarity turns most of these into `potentially_unfamiliar`; 105 train windows stay
  `known_positive`, 80 of them on annotated calls.
* The nearest training SRKW-reference window of these is an SRKW call in 64 % of cases.

Test (after the freeze), 16 SRKW events on the humpback recording (0.78 h) and 2 on a vessel recording:
* **13 of 16 humpback events overlap annotated humpback calls; 82 of 104 test `known_positive` windows lie on
  annotated calls.** At least one of the 3 remaining events shows an unannotated tonal sweep in the spectrogram.
* Spectrograms (`humpback_false_alarm_spectrograms.png`) show harmonic tonal sweeps at 1-2.5 kHz, structurally
  similar to SRKW calls.
* **AST's classifier is also positive on all 16**, so this is not specific to Perch.
* Phase 5 unfamiliarity of these events: mean 0.55-0.64, just under the 0.640 threshold. All 16 overlap
  unfamiliar segments.
* The anomaly score is high for these events (median 68 against the Pod.Cast background) and just as high for
  real SRKW events (64). Anomaly scores therefore cannot separate humpback confusions from SRKW calls.
* The recording-level "out of condition" flag (more than 50 % of windows anomalous against Pod.Cast
  background) marks all 16 humpback events and both vessel events. But it also marks 12 of 20 Pod.Cast test
  recordings (and 2 of 22 val recordings) because SRKW calls are themselves anomalous. Used as a filter it
  removes 26 % of test recall and 9 % of val recall, so it stays an informational flag.

**Conclusion.** The false alarms are a classifier limitation: confusion with structurally similar humpback calls
from a recording chain and day the classifier never trained on. The fix belongs in the classifier, for example
humpback calls as hard negatives from more days, not in anomaly filtering.

## J. MBARI and sperm-whale exploratory findings (no labels, no accuracy claims)

* **MBARI** (8 recordings, 4,768 inference windows): 85 % of windows score above the threshold and 148 anomaly
  events cover 3,990 s. The rate by recording date ranges from 0.44 (2019-09) to 1.00 (2016-11). This mainly
  reflects the different site and the 16 kHz chain: MBARI is far from the Orcasound baseline as a whole. It is
  not a finding of unusual biology. A site-specific baseline is not possible without labelled MBARI background.
* **Sperm-whale recordings**: 63 % of windows flagged, 38 events. All flagged windows come from the Orcasound Lab
  2018 file (65 %); the 250 kHz Lime Kiln file has 0 %. These are exploratory and unverified. They are not
  evidence of sperm whales.
* In UMAP and PCA (fitted on the reference only), MBARI and the sperm file form their own regions. Clusters show
  embedding similarity, not species identity.

## K. Threshold selection (validation only)

| Perch policy | Threshold | Val FPR (bg) | SRKW det. | HB call det. | HB gap flagged | Vessel flagged |
|---|---|---|---|---|---|---|
| val p95 | 48.60 | 0.053 | 0.78 | 0.94 | 0.087 | 0.75 |
| **val p97.5 (final)** | **53.16** | **0.026** | **0.66** | **0.90** | **0.007** | **0.18** |
| val p99 | 62.18 | 0.013 | 0.42 | 0.39 | 0.000 | 0.006 |
| median + 3 MAD | 51.48 | 0.030 | 0.72 | 0.90 | 0.020 | 0.35 |
| train-reference LOO p97.5 (no val) | 55.11 | 0.023 | 0.63 | 0.87 | 0.003 | 0.10 |

* **Group stability is poor.** At the pooled threshold the validation group FPRs are 0.00, 0.20, 0.15 and 0.00.
  The group-bootstrap range of the p97.5 threshold is 47.2-70.2.
* On test, background FPR is 0.12 (groups 0.00-0.16).
* A single global threshold cannot hold a 2.5 % false-flag rate across recording days. Per-day or per-deployment
  recalibration on known background is needed.

## L. Temporal anomaly detection

* Phase 6 segmentation on 1 s-hop windows. Selected on validation: no smoothing, at least 2 anomalous windows,
  no gap bridging, 2 s boundary shrink.
* Outputs: `outputs/phase7/events/anomaly_events_{dev,test}.{csv,json}`. Each event has timestamps, score
  mean/max, exceedance, the composition of classifier states, the max p(SRKW), and overlap flags with SRKW events
  and unfamiliar segments. Window scores are kept in `outputs/phase7/window_scores/`.

| | Val | Test |
|---|---|---|
| Anomaly events (all recordings) | 78 (Pod.Cast 46, vessels 28, humpback 4) | 205 (humpback 139, Pod.Cast 49, vessels 17) |
| Pod.Cast: annotated bouts overlapped | 74 % | 81 % |
| Pod.Cast: events overlapping a bout | 91 % | 76 % |
| Presumed false alarms per hour (SRKW-free time) | 10.7 | 35.3 |
| Humpback annotated calls overlapped (descriptive) | 14 / 16 | 349 / 369 |

The 139 test humpback events reflect the test-day shift (34 % of gap windows flagged): the threshold does not
transfer.

## M. Classifier integration

* Window output (`val_combined_states.csv.gz`) keeps the classifier state, p(SRKW) and unfamiliarity, and adds
  `anomaly_score`, `anomaly_flag` and `combined_state`. `anomalous_activity` = anomalous and not
  `known_positive`.
* On validation: 88 % of `known_positive` windows are anomalous, which is expected for calls against
  background. 4 % of `known_negative` windows are anomalous (127 of 3,084); these are unexplained activity.
  `anomalous_activity` windows fall on vessel (166), Pod.Cast (102) and humpback (84) recordings.

| Rule (SRKW events, IoU 0.3) | Val ΔF1 | Val Δrecall | Deployed | Test ΔF1 (informational) |
|---|---|---|---|---|
| A: suppress events in out-of-condition recordings | -0.084 | -0.091 | no | -0.244 (recall -0.26) |
| B: suppress events whose windows are mostly not anomalous | -0.058 | -0.061 | no | +0.011 (recall -0.019) |

Neither rule met the deployment criterion (ΔF1 ≥ +0.01 with recall drop ≤ 0.02 on validation). Rule B's
small test gain was not used: it was not supported on validation, and adopting it now would be tuning on
test.

## N. Ablation summary (Perch, validation, best configuration per family)

| Family | Baseline | Primary | Fit | Score per 1k windows | Model |
|---|---|---|---|---|---|
| kNN (cosine k20, raw) | podcast | 0.944 | 0.01 s | 42 ms | 3.7 MB |
| kNN (selected: Euclidean k20, std) | extended | 0.942 | 0.04 s | 68 ms | 13.5 MB (reference) |
| Mahalanobis (full, OAS) | extended_robust | 0.950 | 10.8 s | 7,544 ms | 18.9 MB |
| PCA reconstruction (32) | extended_robust | 0.944 | 0.6 s | 33 ms | 0.2 MB |
| Isolation Forest (PCA 128) | extended | 0.938 ± 0.005 | 6.8 s | 120 ms | 2.9 MB |
| Autoencoder (z = 64) | extended | 0.939 ± 0.002 | 15.0 s | 17 ms | 3.3 MB |
| Ensemble (Mahalanobis + kNN) | extended_robust | 0.950 | 25.3 s | | |

Full table: `outputs/reports/phase7/experiment_comparison.csv` (614 rows), all runs in
`experiment_runs.csv.gz`. Figure: `method_baseline_comparison.png`.

## O. Testing

`tests/test_phase7.py` has 29 tests covering:
* detectors on synthetic data
* kNN against brute force, aggregation and exclude-self
* Isolation Forest seeds and contamination invariance
* class-agnostic Mahalanobis reuse
* autoencoder training, early stopping and reproducibility
* ensemble and conditional baselines
* invalid, missing, NaN and wrong-dimension embeddings
* baseline rules on the real stores: train only, group-disjoint, no MBARI or sperm rows, test raises
* robust trimming
* metrics and thresholds
* validation thresholds that use normal data only
* exploratory statistics without accuracy keys
* temporal grouping, gaps, empty recordings, NaN, ordering and recording isolation
* perturbation SNR, gain and low-pass checks
* reproducibility
* storage limits

Full suite in `.venv`: **302 passed, 2 skipped** (TF-only Perch test; symlinks not permitted on Windows). In
`.venv-tf`: 28 passed, 1 skipped (torch absent).

During development I fixed:
* test fixtures that were not separable by cosine distance after standardisation
* pickling of the conditional detector
* AST `predict_proba` returning 1-D
* a final-test bug that offered train+test rows to the baseline builder. The `TestSetAccessError` guard
  stopped it before any test score was computed.
* AST times missing from the store metadata. That run crashed after test scores had been computed but before
  anything was saved or seen; the stage was rerun with the same frozen configuration and hash.

## P. Storage

| Item | Size |
|---|---|
| Synthetic embeddings `data/embeddings/_p7_synthetic` (Perch + AST, 9,200 windows) | 18 MB |
| `outputs/phase7` (window scores, events, figures) | 4.2 MB |
| `outputs/reports/phase7` | 0.5 MB |
| **Phase 7 increase** | **about 23 MB** |
| `data/` total | 2.1 GB |
| Environments (unchanged, reported separately) | `.venv` 4.9 GB, `.venv-tf` 2.0 GB |

No downloads and no deletions; well within the 8 GB target.

## Q. Limitations

* **Labels are a proxy for "anomaly".** Verified calls vs SRKW-free background is the best available, but the
  background is not verified ambient noise. There are no verified novel classes, so the humpback comparisons
  are a known class seen from the background baseline's point of view.
* **One site and two SRKW days.** Cross-site generalisation cannot be claimed. MBARI shows that another site
  looks anomalous as a whole.
* **Thresholds do not transfer across days.** Test background FPR was 12 % against 2.6 % on validation, and
  test humpback gaps were 34 % flagged against 0.7 %.
* **Recording identity dominates** the embedding neighbourhoods (98 % of nearest neighbours come from the same
  recording).
* **The amended selection rule was added after seeing validation results.** It is disclosed and used only
  validation data.
* **Synthetic perturbations are idealised** (generated signals, power-ratio SNR) and are not real-world ground
  truth.
* **Sperm-whale and MBARI findings are descriptive only.**
* **The single test run executed twice.** The first attempt crashed before saving or showing anything; the
  rerun used the same hash.

## R. Phase 8 readiness (explainability)

Available inputs per window: classifier state, p(SRKW), Phase 5 unfamiliarity, anomaly score and flag, and the
combined state. Per event: SRKW events (Phase 6), unfamiliar segments, and anomaly events with timestamps,
state composition and overlap flags, all in CSV or JSON. Phase 8 can use:
* the kNN detector's nearest reference windows as example-based explanations (which training recording a
  window resembles)
* spectrogram panels like the humpback figure
* per-window score timelines like `humpback_test_timeline.png`

Recommended before deployment:
* Recalibrate the threshold per deployment or day on known background.
* Add humpback calls from more days as hard negatives for the SRKW classifier.
* Keep anomaly output advisory.
