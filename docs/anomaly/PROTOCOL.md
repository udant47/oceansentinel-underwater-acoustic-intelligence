# Phase 7 anomaly detection protocol

Written before any validation scoring. Config: `configs/anomaly.yaml`. Code: `src/oceansentinel/anomaly/`,
driver `scripts/phase7_run.py`, synthetic set `scripts/phase7_synthetic_embed.py`.

## 1. Three different tasks

| Task | Question | Reference | Output | Phase |
|---|---|---|---|---|
| Classification | Does this window resemble a known supervised class (SRKW call)? | labelled SRKW positives/negatives | p(SRKW) | 4B |
| Open-set recognition | Is this window outside the classifier's known classes? | train Pod.Cast windows (both classes) | kNN-1 unfamiliarity, `potentially_unfamiliar` | 5 |
| Anomaly detection | Does this window deviate from an established *background* distribution? | train background windows (baseline) | anomaly score, `anomalous_activity` | 7 |

Metrics of the three tasks are never pooled. An anomaly score says "unusual relative to the baseline", never
which species, and never "new species". Unusual can mean biology, vessels, weather, equipment, or a different
recording chain.

## 2. Baselines (train split only)

* `podcast_background`: Pod.Cast windows labelled SRKW-negative without the uncertain flag. They are verified
  free of SRKW calls only; other sounds can be present.
* `extended_background`: `podcast_background` plus the humpback-recording gaps between Raven selections
  (`unannotated`, no uncertain flag). These gaps are not verified call-free. They add the 44.1 kHz chain.
* `extended_robust`: `extended_background` minus the 5 % of windows with the largest leave-one-out 5-NN cosine
  distance. This rule is fixed here and is not tuned per method.
* `extended_conditional`: one reference per recording chain (source sample rate). Queries from a chain not in
  training fall back to the global reference and are reported.
* `site_all`: every usable training window from Orcasound Lab (SRKW calls, humpback calls, vessels,
  background).

Site-specific baselines across sites are impossible: every labelled recording is from Orcasound Lab. MBARI
(another site) has no labels. Sperm-whale recordings are unverified. Neither ever enters a baseline.

## 3. Validation evaluation sets

The labels are verified, but they are only a proxy for "acoustic activity vs background".
* normal: val Pod.Cast SRKW-negative windows (304 windows, 21 recordings, 4 groups)
* SRKW-call windows (205): same recording chain as normal
* humpback-call windows (31, one recording/day) vs humpback unannotated gaps (687, same recording). The gaps may
  contain unannotated calls, so this AUROC is a conservative lower bound.
* vessel windows (360, recording-level weak labels): reported separately as a condition shift
* sperm (743) and MBARI (1,912): descriptive statistics only

**Primary metric** = mean of AUROC(SRKW vs normal) and AUROC(humpback call vs humpback gap). Both are within one
recording chain, so recording chain does not explain the result. Cross-chain AUROCs (humpback call vs
Pod.Cast normal, vessel vs normal, humpback gap vs normal) are reported as recording-condition indicators.
Selection uses the best primary metric. Ties within 0.01 go to the simpler option (family order kNN,
Mahalanobis, PCA reconstruction, Isolation Forest, autoencoder, ensemble; then baseline order as listed above).
Seeds are averaged for stochastic methods.

## 4. Methods

kNN (k 1/5/10/20, cosine/euclidean, k-th/mean/median distance, standardised or raw); Isolation Forest
(200 trees, no PCA / PCA 32 / PCA 128, 5 seeds); class-agnostic Mahalanobis (Phase 5 estimator, PCA
16-256 or full, Ledoit-Wolf/OAS); PCA reconstruction (linear autoencoder); MLP autoencoder (1536-256-z-256-1536,
z in 16/32/64, dropout 0.1, weight decay 1e-4, input noise, early stopping on held-out *training groups*,
3 seeds, podcast/extended baselines only); standardised-score ensemble of the two best families.

## 5. Thresholds

The candidates are the 95, 97.5 and 99th percentiles of validation normal scores, median + 3 MAD, and the
97.5th percentile of leave-one-out training reference scores (needs no validation data). The pre-registered
operating point is **val p97.5**, a 2.5 % target false-flag rate on background windows. Stability is checked
per validation group and with a group bootstrap.

## 6. Temporal anomaly events

Phase 6 segmentation engine on 1 s-hop inference windows; grid: rolling-median smoothing 1/3 windows, minimum
1/2/3 anomalous windows, bridge 0/1 gap windows, 2 s boundary shrink. Selection on val Pod.Cast recordings: overlap
F = harmonic mean of (fraction of annotated call bouts overlapped by an anomaly event) and (fraction of anomaly
events overlapping a bout). Events that overlap no bout are "presumed false alarms": the time is SRKW-free,
but other sounds may be present. Anomaly events are never merged with SRKW events; overlaps are reported.

## 7. Classifier integration (validation decides; never automatic suppression)

Window output keeps the classifier state and adds `anomaly_flag`. The combined state is `anomalous_activity`
when a window is anomalous and not `known_positive`. Candidate event rules:
* A: SRKW events in recordings where > 50 % of windows are anomalous against `podcast_background` (the
  classifier's training condition) are "out of condition".
* B: SRKW events whose windows are mostly not anomalous against the selected baseline are questionable,
  because true calls should stand out from background.
A rule is deployed as a filter only if validation event F1 at IoU 0.3 improves by >= 0.01 with a recall drop
<= 0.02. Otherwise it stays a flag. Original classifier outputs are always kept.

## 8. Test

Test labels and embeddings are used once, in `final_test`, after `freeze` writes the configuration and its
SHA-256. The test humpback false-alarm investigation happens in that same stage, after the freeze. Its
development counterpart uses train/val humpback recordings, which the SRKW classifier never trained on.

## 9. Synthetic experiments (separate from real-world evaluation)

Carriers are 100 val SRKW-negative and 100 val SRKW-call windows (round-robin over recordings, fixed seed).
* Background carriers: injected synthetic upsweep, FM whistle, click train, or ship-like noise at
  -10/0/5/10/20 dB signal-to-carrier ratio.
* All carriers: white or ship-like noise at 20/10/5/0 dB carrier-to-noise ratio, gain of ±10 dB, and
  band-limiting to 4 or 8 kHz.
Embeddings are stored in `data/embeddings/_p7_synthetic/` and are never used for training, baselines or
thresholds.

## 10. Amendment 1 (after the validation grid, before any test access)

The pre-registered rule selected kNN-5 cosine (raw) on `podcast_background`. Its primary metric was 0.941,
inside the 0.01 tie band of the best (0.950). On validation it flagged 95 % of the humpback-recording gaps,
100 % of vessel windows and almost all sperm/MBARI windows. In other words, it detected "not the Pod.Cast
recording chain" rather than unusual activity. The brief's priority on low false-alarm rates and on not
treating every unfamiliar sound as an anomaly was not captured by the primary metric. Amendment: among the
near-ties, discard candidates that flag more than 5 % of the validation humpback-recording gaps (unverified
background of the 44.1 kHz chain) at the p97.5 operating point, then apply the original simplicity order.
Result: kNN k = 20, Euclidean, standardised, `extended_background` (primary 0.942; gap flag rate 0.7 %).
AST: Isolation Forest on `extended_background` (unchanged; gap flag 0.6 %). The original selection and its
numbers are kept in `phase7_results.json` (`grid.selected_original`). Only validation data was used.
