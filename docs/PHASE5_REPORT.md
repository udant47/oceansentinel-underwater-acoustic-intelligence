# OceanSentinel Phase 5 report: confidence, unknown detection and open-set recognition

Date: 2026-12-01, MSI laptop (CPU). Outputs: `outputs/reports/phase5/phase5_results.json`,
`outputs/reports/phase5/sperm_perch_indication.json`, `outputs/reports/phase5/figures/`,
`outputs/models/phase5/openset_policy.joblib`, `data/embeddings/_p5_chainmatched/perch/`, `outputs/experiments/*p5_*`.
Protocol (pre-registered): `docs/openset/PROTOCOL.md`, `configs/openset.yaml`.

**Headline.** The binary SRKW detector's own confidence cannot detect unfamiliar sounds (it labels 87 % of humpback
calls as SRKW, mostly with high confidence). An embedding-distance score (cosine 1-nearest-neighbour to the training
windows) flags most humpback calls as unfamiliar: test AUROC 0.955 (0.942 after recording-chain matching), 86 %
(80 %) unknown recall at 91 % known acceptance. The unknown benchmark has **one recording day per split**, so this
measures detection of one specific shift at one site, not general open-set recognition.

## A. Phase 0-4B integration
Reused: Phase 4B selected model (`outputs/models/phase4b/perch_srkw_selected.joblib`) and its temperature calibration
(refitted on train OOF, T = 1.60), Perch/AST HDF5 embeddings, eligibility (`train/eligibility.py`, lp1.0),
`train/optimize.py` (data, calibrator, metrics), `train/baselines.py` (group bootstrap, ECE), test guard
(`load_dev`), `embed/extract.py` (new `chain_rate` option), `ExperimentRun`. New: `src/oceansentinel/openset/`
(`scores.py`, `policy.py`), `scripts/phase5_run.py`, `scripts/phase5_sperm_check.py`, `tests/test_phase5.py`.

## B. Unknown-data audit
* **Humpback confirmed calls**: 31 val windows (1 day, 2021-10-03), 501 test windows (1 day, 2021-10-26); a verified
  class the SRKW detector never saw -> the only defensible unknown-class benchmark. Confounded with recording chain
  (44.1 kHz stereo, 2021) -> a chain-controlled copy was embedded (44.1 -> 20 kHz -> 32 kHz, 1,847 windows, 183 s).
* **Sperm whale** (743 windows): exploratory. Perch's own head ranks *Physeter macrocephalus* at median 10,582 of
  14,795 (0 windows in the top 10), the same as on Pod.Cast negatives (10,808). There is **no supporting evidence of
  sperm-whale presence**; the recordings stay exploratory and unverified.
* **MBARI** (1,912 windows): unlabelled, other site, 16 kHz chain: exploratory only.
* **Vessel** windows (360 val): recording-level weak labels: exploratory only.
* **Pod.Cast negatives** are the detector's known background, not unknowns. Humpback unannotated gaps (687 val) are
  excluded (content unverified).

## C. Evaluation protocol
Reference distributions (scaler, PCA, means, shrinkage covariance, kNN set, temperature) fitted on **train Pod.Cast**
windows only (1,478 windows, 10 groups). Method chosen on val (known: 509 windows / 4 groups; unknown: 31 humpback
windows / 1 group) by mean AUROC over the original and chain-matched humpback copies; ties within 0.01 to the simpler
method. Unfamiliar threshold = 95th percentile of the score on known val windows (no unknown labels used).
Low-confidence band from train OOF errors. Test opened once, in a separate stage, with everything frozen.

## D. Confidence baseline (max probability) and G. energy
| Method (val) | AUROC orig / chain-matched | AUPR unknown | FPR @ 95 % TPR | Unknown recall @ 95 % known acceptance |
|---|---|---|---|---|
| Max probability (temperature-scaled) | 0.414 / 0.361 | 0.053 / 0.056 | 1.00 / 1.00 | 0.00 / 0.13 |
| Energy (binary logits) | 0.166 / 0.141 | 0.035 / 0.036 | 1.00 / 1.00 | 0.00 / 0.00 |

Both are worse than chance: humpback calls receive *confident SRKW* probabilities (mean p(SRKW) 0.88, 87 % >= 0.5,
94 % with |p - 0.5| > 0.4). For a two-logit model the energy score is a monotone function of the logit (verified by a
unit test), so it only ranks "SRKW-ness". A multiclass known-class model was not built: within the detector's
recording chain only two known classes exist.

## E. Mahalanobis and F. kNN (val)
| Method | AUROC orig / chain | AUPR | FPR @ 95 % TPR | Unknown recall @ thr | Notes |
|---|---|---|---|---|---|
| Mahalanobis, PCA 32 + Ledoit-Wolf | 0.777 / 0.822 | 0.12 / 0.18 | 0.38 / 0.37 | 0.10 / 0.26 | shrinkage 0.027, cond. 13 |
| Mahalanobis, PCA 128 + LW | 0.973 / 0.970 | 0.57 / 0.57 | 0.08 / 0.10 | 0.84 / 0.81 | shrinkage 0.036, cond. 58 |
| Mahalanobis, full 1,536-D + LW | 0.985 / 0.976 | 0.66 / 0.56 | 0.04 / 0.06 | 1.00 / 0.94 | shrinkage 0.040, cond. 3,200 |
| **kNN cosine, k = 1 (selected)** | **0.988 / 0.974** | **0.90 / 0.83** | 0.06 / 0.10 | 0.90 / 0.81 | simplest of the ties |
| kNN cosine, k = 10 | 0.987 / 0.976 | 0.90 / 0.86 | 0.08 / 0.15 | 0.87 / 0.84 | |

Class means and covariances come only from train windows; with 1,478 samples in 1,536 dimensions the full covariance
is singular, so Ledoit-Wolf shrinkage (or train-fitted PCA) is required. AST challenger (val, original chain): kNN
AUROC 0.688, Mahalanobis-32 0.505: Perch embeddings separate the shift far better.

## H. Threshold and rejection policy (frozen)
* `potentially_unfamiliar`: kNN-1 cosine distance >= **0.640** (95 % known-val acceptance; group-bootstrap range of the
  threshold 0.584-0.679).
* `low_confidence`: calibrated p(SRKW) within 0.5 +/- **0.222** (covers 50 % of train OOF errors).
* `known_positive` / `known_negative`: otherwise, p >= 0.5.
Val: known coverage (accepted as known) 90.0 %; on accepted windows precision 0.992, FPR 0.003, macro-F1 0.873 (vs 0.960 /
0.020 / 0.853 on all). SRKW-call windows are flagged unfamiliar more often (11.7 %) than no-call windows (0.7 %): calls
are more variable than background, so the policy costs SRKW recall.

## I. Calibration
Temperature scaling on known val: Brier 0.121 -> 0.116, ECE 0.119 -> 0.100. It does nothing for unknowns: calibrated
probabilities on humpback calls are confidently wrong. Calibration for known classes is not calibration for unknowns.

## J. Confound analysis (known val unless stated)
* Recording identity explains 43 % (no-call) and 33 % (SRKW) of the variance of the unknown score: **rejection is
  strongly recording-dependent**.
* Train windows score ~0 in-sample (they are their own neighbours) vs 0.46 on val: distances measure
  "different from the training recordings"; any new session is somewhat unfamiliar.
* Day: mean score 0.439 (2017) vs 0.470 (2019); flagged 4.3 % vs 5.4 %: a small day effect.
* Loudness: Spearman correlation of score with window RMS -0.16: weak.
* Recording chain: matching the humpback audio to the 20 kHz Pod.Cast chain lowered AUROC only slightly (val 0.988 ->
  0.974; test 0.955 -> 0.942), so bandwidth above 10 kHz is not the main cue. Other chain/season differences (2021 vs
  2017/2019, stereo hydrophone) cannot be removed with the available data.
* Exploratory flag rates: sperm recordings 66 %, MBARI 50 %, vessel windows 19 %, all at the same threshold. These are
  descriptive only (no verified labels).

## K. Metrics (final test, frozen configuration, opened once)
| | Original humpback chain | Chain-matched humpback |
|---|---|---|
| AUROC | **0.955** | 0.942 |
| AUPR (unknown) | 0.945 | 0.930 |
| FPR @ 95 % TPR | 0.200 | 0.226 |
| Unknown recall @ 0.640 | 0.858 | 0.800 |
| Known acceptance (false rejection) | 0.912 (0.088) | 0.912 |
| Unknown precision | 0.913 | 0.907 |

Known test windows: 464 (5 groups); unknown: 501 (1 group). Known acceptance 95 % group CI [0.879, 0.988]; no interval
for unknown metrics (one group). Policy states on test: SRKW calls 139 positive / 24 negative / 15 low-confidence / 29
unfamiliar; no-call 200 negative / 15 positive / 30 low / 12 unfamiliar; humpback (original) 430 of 501 unfamiliar,
30 still accepted as SRKW.
**Known-class test performance (first use of test for the 4B detector):** all known windows PR-AUC 0.918, macro-F1
0.860, precision 0.849, recall 0.841, FPR 0.121, Brier 0.108, ECE 0.080; accepted windows only (coverage 81.5 %)
PR-AUC 0.941, macro-F1 0.894, precision 0.903, FPR 0.070. Test FPR is clearly higher than on val (0.020), one more sign
of session-to-session variability.

## L. Testing
Full suite **258 passed, 2 skipped** (symlink; Perch SavedModel test runs in `.venv-tf`), 0 failed. 14 new Phase 5 tests:
max-probability symmetry, energy monotonicity (the binary limitation), Mahalanobis vs closed form, shrinkage when
dimensions exceed samples, kNN incl. self-exclusion and the cosine scale-invariance limitation, open-set metrics
(none without unknown labels), known-only threshold, low-confidence band, policy precedence, reproducibility, unknown /
sperm / MBARI / humpback-gap label handling, test isolation, reference-set integrity. A first kNN test failed because
cosine distance ignores magnitude shifts; the test now documents that limitation.

## M. Storage
Budgeted 3.06 GiB of 10 GiB (Phase 5 added 5.9 MB chain-matched embeddings, 184 KB reports). Environments 6.59 GiB.

## N. Limitations
* One unknown class, one recording day per split, same site: no claim of general unknown-class detection.
* Scores depend strongly on recording identity; a new session of a known class is partly "unfamiliar" (8.8 % of known
  test windows rejected, more among SRKW calls).
* Sperm-whale presence unverified (no model-based support); MBARI unlabelled: exploratory only.
* Cosine kNN ignores pure gain/magnitude changes.
* No multiclass known-class model is possible with the current label structure.

## O. Phase 6 readiness (temporal event detection)
Each window will carry: calibrated p(SRKW), kNN unfamiliarity score and the four-state label. For event detection:
merge consecutive `known_positive` windows (1 s inference hop) into SRKW events; keep `low_confidence` windows as
event-boundary candidates (extend or split events, never start one alone); report `potentially_unfamiliar` runs as
separate "unfamiliar segments" for review instead of forcing them into SRKW / no-call. Inference-hop embeddings
(`infer_5s` manifest, 30,025 windows) still need extracting (~45 min Perch CPU). Phase 6 should evaluate events against
Pod.Cast call boundaries on val, with test used once.
