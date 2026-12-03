# Phase 6 Report: Temporal Event Detection, Segmentation and Event-Level Evaluation

Date: 2026-12-01. Status: complete. Phase 7 not started.

## Summary

OceanSentinel now turns a stream of overlapping 5 s windows into timestamped SRKW events, with separate
"potentially unfamiliar" segments. The classifier (Phase 4B) and open-set policy (Phase 5) were reused frozen.
Segmentation parameters were chosen on validation only, frozen with a SHA-256 hash, and the test set was
evaluated exactly once.

| Primary metric: bout-level F1 at IoU 0.3 | Validation | Test (single run) |
|---|---|---|
| Precision | 0.784 | 0.488 |
| Recall | 0.439 | 0.377 |
| F1 | 0.563 | 0.426 (group bootstrap 95% CI 0.40 to 0.62, 5 groups) |
| FP per annotated hour | 21.4 | 61.7 |
| Mean IoU of matched events | 0.52 | 0.49 |
| Onset / offset median absolute error | 1.77 s / 1.61 s | 1.73 s / 1.74 s |

The drop from validation to test is mostly precision: on test, more predicted events land between or across
annotated bouts. The event layer is limited by the window classifier's recall (window-level recall 0.56 val,
0.66 test) and by 5 s windows being much longer than the ~1.5 s SRKW calls.

## A. Architecture

```
audio -> infer_5s windows (5 s, 1 s hop) -> Perch 2.0 embedding (1536-d, float16 HDF5)
      -> frozen Phase 4B LogReg + temperature T=1.6015 -> p(SRKW)
      -> frozen Phase 5 kNN-1 cosine distance (1,478 train SRKW windows) -> unfamiliarity
      -> Phase 5 RejectionPolicy -> state per window
           known_positive | known_negative | low_confidence (p in 0.5 +/- 0.2225) | potentially_unfamiliar (dist >= 0.640)
      -> per-recording segmentation -> SRKW events + unfamiliar segments (+ overlap flags)
      -> one-to-one IoU matching vs Pod.Cast annotations -> event metrics
```

Code: `src/oceansentinel/events/{predictions,segmentation,matching}.py`, driver `scripts/phase6_run.py`
(stages `predict_dev`, `grid`, `freeze`, `dev_events`, `figures`, and an explicit `final_test`),
config `configs/events.yaml`, tests `tests/test_phase6.py`.

Segmentation rules (all configurable, enforced in tests):
- An event can start only at a `known_positive` window; `low_confidence` windows may extend an event at its
  edges or bridge gaps up to `max_lowconf_bridge`, but never start one.
- `known_negative` gaps up to `max_negative_gap` may be bridged; a `potentially_unfamiliar` window always breaks
  an event.
- Event times come from actual window timestamps (overlap-aware, never summed durations); events never span
  recordings; non-increasing or duplicated timestamps raise an error; missing windows are respected.
- Refined boundaries shrink both raw ends by `boundary_shrink_s` (2 s = window-centre frames). Runs that would
  invert collapse to a 1 s interval at their centre.
- Event confidence = mean p(SRKW) x fraction of positive windows. It is an interpretable summary of
  non-independent windows, **not a calibrated probability**. Unfamiliarity is reported separately
  (`unf_mean`, `unf_max`, `overlaps_unfamiliar`) and is never folded into the SRKW score.
- Unfamiliar segments are runs of `potentially_unfamiliar` windows. They are never labelled SRKW or a species.

## B. Data processed and inference windows

Inference-hop embeddings were extracted with the Perch SavedModel (CPU, `.venv-tf`): validation batch first
(1,855 windows, all checks passed), then the full run, resumable.

| Split | Windows | Recordings |
|---|---|---|
| val | 3,964 | 26 |
| test | 4,570 | 23 |
| unknown_eval (sperm whale) | 1,853 | 2 |
| unlabeled (MBARI) | 4,768 | 8 |
| **Total** | **13,300** | 59 |

Throughput 11.2 windows/s (1,191 s), peak RSS 2.27 GB. Integrity check (`outputs/reports/phase6/extraction_check.json`):
dimension 1536, all finite, no duplicates, all windows in the manifest, times match, 1 s hop spacing, no missing
windows, and agreement with Phase 3 embeddings for shared windows (minimum cosine 0.99981). Train-split
inference windows were not extracted because nothing is retrained.

The frozen predictor reproduced Phase 5 exactly: identical validation state counts.

## C. Ground truth and matching

- Evaluated recordings: Pod.Cast recordings with `annotation_scope = srkw_call` (val 22 recordings, 0.374 h,
  145 calls; test 20 recordings, 0.340 h, 146 calls).
- Primary ground truth: **bouts**, calls merged when the silent gap is < 2 s (val 66, test 53). Secondary:
  individual calls. Uncertain regions (exclusions, human "?") are ignore regions; there were none in val or
  test.
- Matching: optimal one-to-one assignment (Hungarian, maximising IoU) per recording, at IoU 0.1, 0.3 and 0.5;
  primary IoU 0.3.

## D. Validation grid and selected configuration

108 configurations (min positive windows {1,2,3} x low-confidence bridge {0,1,2} x negative gap {0,1,2} x
boundary shrink {0,2} s x min duration {0,2} s), scored on validation bout F1 at IoU 0.3, with ties within
0.01 broken toward the simpler rule set.

**Frozen config** (`outputs/reports/phase6/frozen_event_config.json`,
sha256 `a5438ccc24744fe1490bbef20cf32a58f558dd42de0e43aa69529b7c2ed0271c`):
`min_positive_windows=3, max_lowconf_bridge=0, max_negative_gap=0, boundary_shrink_s=2.0, min_duration_s=0,
extend_with_lowconf_edges=True`.

Findings:
- Boundary shrink of 2 s is the only factor that matters: best F1 0.404 without it, 0.563 with it.
- Bridging and minimum duration had negligible effect; 7 configurations were within the tie tolerance.
- Leave-one-group-out stability: the chosen config was best in 3 of 4 held-out folds. With group g0012 dropped,
  `pos1_low0_neg0_shr2_dur2` scored 0.667 against 0.636 for the chosen one.

## E. Validation metrics (chosen config)

| GT | IoU | TP | FP | FN | P | R | F1 | Macro F1 (rec) | FP/h | Mean IoU |
|---|---|---|---|---|---|---|---|---|---|---|
| bouts | 0.1 | 34 | 3 | 32 | 0.919 | 0.515 | 0.660 | 0.734 | 8.0 | 0.48 |
| bouts | 0.3 | 29 | 8 | 37 | 0.784 | 0.439 | 0.563 | 0.625 | 21.4 | 0.52 |
| bouts | 0.5 | 17 | 20 | 49 | 0.459 | 0.258 | 0.330 | 0.396 | 53.4 | 0.64 |
| calls | 0.1 | 37 | 0 | 108 | 1.000 | 0.255 | 0.407 | 0.533 | 0.0 | 0.29 |
| calls | 0.3 | 18 | 19 | 127 | 0.486 | 0.124 | 0.198 | 0.300 | 50.8 | 0.38 |
| calls | 0.5 | 2 | 35 | 143 | 0.054 | 0.014 | 0.022 | 0.076 | 93.5 | 0.54 |

Bouts at IoU 0.3: onset mean error -1.05 s (median absolute 1.77 s), offset mean +0.76 s (median absolute
1.61 s), mean duration error +1.82 s.

## F. Test metrics (single run with the frozen config)

Run once after the freeze; the hash was verified before running and the script refuses to run again if
test events already exist.

| GT | IoU | TP | FP | FN | P | R | F1 | Macro F1 (rec) | FP/h | Mean IoU |
|---|---|---|---|---|---|---|---|---|---|---|
| bouts | 0.1 | 27 | 14 | 26 | 0.659 | 0.509 | 0.574 | 0.545 | 41.1 | 0.43 |
| bouts | 0.3 | 20 | 21 | 33 | 0.488 | 0.377 | 0.426 | 0.397 | 61.7 | 0.49 |
| bouts | 0.5 | 8 | 33 | 45 | 0.195 | 0.151 | 0.170 | 0.172 | 97.0 | 0.67 |
| calls | 0.1 | 31 | 10 | 115 | 0.756 | 0.212 | 0.332 | | | |
| calls | 0.3 | 18 | 23 | 128 | 0.439 | 0.123 | 0.193 | | | |
| calls | 0.5 | 1 | 40 | 145 | 0.024 | 0.007 | 0.011 | | | |

Bouts at IoU 0.3: onset mean +0.82 s (median absolute 1.73 s), offset mean +0.92 s (median absolute 1.74 s),
duration error +0.10 s. Group bootstrap (5 test groups, 1,999 replicates) of bout F1 at IoU 0.3: 95% CI
0.40 to 0.62, std 0.063. With 53 bouts in 0.34 h, the interval is wide and a single test day dominates.

**Non-target recordings (not part of the metrics above).** Test humpback and vessel recordings carry no SRKW
annotations, so they are not in the matched metrics. On them the detector produced 16 SRKW events in
0.78 h of humpback audio and 2 in 0.17 h of vessel audio, about 19 presumed false alarms per hour. On
validation the same recordings types produced 0 events in 0.75 h. These recordings were never checked for
SRKW, so "presumed" is deliberate. This matches the humpback test-day shift already seen in Phases 4B and 5
(104 `known_positive` humpback test windows against 4 on validation).

## G. Event-level vs window-level

Window-level reference with the same frozen states (inference-hop windows with >= 0.5 s call overlap positive,
ambiguous windows dropped, positive = `known_positive`): val P 0.993 / R 0.560 / F1 0.716; test P 0.894 /
R 0.659 / F1 0.759.

Window-level test F1 is *higher* than validation, but event-level test F1 is *lower*. The window classifier
finds SRKW sound in roughly the right places; the loss comes from turning windows into intervals. 5 s windows
smear onsets and offsets over several seconds, a single event often spans two annotated bouts that are
2 to 5 s apart, and a bout can split into two events around a low-confidence or unfamiliar window. Each of those
costs a TP and adds an FP at IoU 0.3. Call-level scores are low for the same reason: ~1.5 s calls cannot be
resolved from 5 s windows.

## H. Unfamiliar segments and other splits

| Split | Events | Unfamiliar segments | Events overlapping unfamiliar | Notes |
|---|---|---|---|---|
| val | 37 (all Pod.Cast) | 134 (humpback 67, vessels 44, Pod.Cast 23) | 12 | |
| test | 59 (Pod.Cast 41, humpback 16, vessels 2) | 276 (humpback 218, Pod.Cast 44, vessels 14) | 45 | |
| unknown_eval (sperm whale) | 3 | 134 | 3 | presence of sperm whale still unverified |
| unlabeled (MBARI) | 13 | 216 | 13 | no labels; not evaluated |

All 16 MBARI/sperm events overlap unfamiliar segments, so a reviewer would see them flagged. Unfamiliar segments
are "outside the training reference set", not new species.

## I. Failure cases (figures)

- `example_false_positive.png`: a single predicted event covers two GT bouts about 5 s apart, so only one can
  match; the second becomes FN and the remaining event fragment an FP.
- `example_missed.png`: a 6 s bout where p(SRKW) stays below 0.4 and the kNN distance rises above 0.640, so the
  windows are `potentially_unfamiliar`/negative and no event can start. A short positive run earlier in the same
  recording (2 positive windows) is dropped by the 3-window minimum.
- `example_unfamiliar_overlap.png`: one long annotated bout (about 19 s) where a single unfamiliar window in the
  middle splits the detection into two events; one matches, the other counts as an FP.
- `example_correct.png`: a well-isolated bout matched with IoU > 0.5.

## J. Figures

In `outputs/phase6/figures/`: `example_correct.png`, `example_missed.png`, `example_false_positive.png`,
`example_unfamiliar_overlap.png` (timelines of p, unfamiliarity with threshold, states, GT calls/bouts and
predictions), `grid_precision_recall.png` (all 108 configs, val), `iou_onset_offset_val.png`,
`per_recording_val.png`, `test_summary.png` (val vs test F1, test onset/offset errors, test IoU; made by
`scripts/phase6_test_figure.py` from the saved results only).

## K. Tests

`tests/test_phase6.py`: 15 tests (overlap-aware timestamps, low-confidence bridging limits and never starting,
negative gaps, unfamiliar breaks/segments/overlap flags, min positives, shrink and collapse, confidence stats,
order/duplicate rejection, missing windows, IoU and bouts, one-to-one matching, ignore regions and empty inputs,
recording isolation, reproducibility, config-hash change). Full suite: **273 passed, 2 skipped** (TF-only
Perch test in the torch env, and symlinks not permitted on Windows); Phase 6 tests also pass in `.venv-tf`.

## L. Storage

| Item | Size |
|---|---|
| Inference-hop embeddings `data/embeddings/infer` | 53 MB |
| `outputs/phase6` (window predictions, events, figures) | 0.9 MB |
| `outputs/reports/phase6` | 4.0 MB |
| Phase 6 increase | about 58 MB |
| `data/` total | 2.1 GB |
| Environments (reported separately) | `.venv` 4.9 GB, `.venv-tf` 2.0 GB |

Within the 8 GB target excluding environments. No downloads, no deletions.

## M. Integrity and limitations

- **Test discipline.** Test annotations were not used for any selection. The test set was scored once, after the
  freeze. Disclosure: the Phase 6 extraction check read *test embeddings* (not annotations) to validate
  integrity, and earlier phases already reported window-level test results for the same classifier.
- **Small and narrow.** About 0.34 to 0.37 h of annotated SRKW audio per split, from only two recording days
  (2017-09-27, 2019-07-05). Humpback comes from one day per split. Generalisation to other days, sites or
  hydrophones is unknown.
- **Resolution.** 5 s windows with 1 s hop cannot localise ~1.5 s calls; event boundaries are good to about
  ±2 s. Call-level F1 is not meaningful beyond IoU 0.1.
- **Recall ceiling.** Events cannot exceed the window classifier's recall, and low-confidence windows never start
  events.
- **Not calibrated.** Event confidence is a heuristic summary, not a probability.
- **Validation selection noise.** Many configs tie; the choice is stable in 3 of 4 held-out groups only.
- **Non-target false alarms** on the test humpback day (about 20 per hour) are outside the matched metrics but real
  for deployment.

## N. Recommendations for Phase 7

1. Finer temporal resolution for boundaries: a short-hop or frame-level head (e.g. 1 to 2 s windows or Perch
   frame outputs) used only to refine onsets/offsets inside detected events.
2. Address the humpback-day false alarms, e.g. add humpback windows as hard negatives across more days, or
   require low unfamiliarity for event start.
3. Report event-level performance per recording day once more SRKW days are available; the current CI is wide.
4. Keep bouts (gap 2 s) as the primary operational unit; calls only as a secondary diagnostic.
