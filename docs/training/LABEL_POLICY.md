# OceanSentinel label policy lp1.0 (Phase 4A)

Implemented in `src/oceansentinel/train/eligibility.py`, configured in `configs/training.yaml`, materialised in
`data/processed/eligibility/` (`eligibility_train_5s.csv.gz`, `eligibility_train_ast.csv.gz`,
`eligibility_vessel_recording.csv`). Eligibility is **per task**: a window can be usable for one task and not
another. Only `positive` and `negative` are ordinary supervised examples.

## Statuses

| Status | Meaning |
|---|---|
| positive | confirmed example of the task's target (verified human annotation; or a recording-level bag positive) |
| negative | confirmed absence for *this* task only |
| partial_positive | overlaps a confirmed event by less than min(0.5 s, event length); excluded in lp1.0 |
| weak | recording-level label only (vessel windows); never a window label |
| uncertain | touches an uncertain/excluded annotation (`?` tags, humpback `Whistle`/`Unknown_*`) |
| unannotated | no annotation and the source does not state exhaustive annotation |
| excluded | multi-label or unsupported |
| not_applicable | outside the task's source scope (e.g. a humpback window for SRKW detection) |
| unknown_eval | sperm-whale recordings: exploratory unknown-detection only (presence unverified) |
| unlabeled_exploratory | MBARI: representation/anomaly exploration only |

## Rules by class

**Killer whale (SRKW), task `srkw_detection`, Pod.Cast recordings only**
* P1 positive: window `positive` with label toothed_whale. P2: stays positive even if it also touches an
  uncertain region (a confirmed call is still present). P3 negative: Pod.Cast `negative` window **and** no
  uncertain flag (the Pod.Cast README states unlabelled time is negative for SRKW calls). P4 partial overlap and
  `?`-only regions are never negatives.

**Humpback**
* Positive for `call_species` (humpback call vs SRKW call) when a single confirmed call overlaps >= min(0.5 s,
  call length) and no uncertain annotation (e.g. `Whistle`, which may be another species) touches the window.
* Gaps between Raven selections are `unannotated`, never negatives: the annotator did not state exhaustive
  labelling. Consequently **humpback detection (call vs no call) is not supported** in lp1.0: no verified
  humpback negatives exist (`humpback_detection.supported: false`).
* Partial windows (positive overlap below the threshold) are excluded; Phase 4B can test including them with
  reduced weight using the stored `max_overlap_s`/`event_coverage`.

**Vessel, task `vessel_recording`**
* Unit = recording (bag of windows, mean-pooled embedding). Positive: the 17 documented passage recordings.
  Negative: Pod.Cast and humpback recordings, recorded as **weak negatives** because vessel absence was never
  verified (and one Pod.Cast recording is consistently scored as vessel-like; see the report). No window-level
  vessel labels or event boundaries are created.

**Negatives are task-specific.** An SRKW-negative Pod.Cast window is a negative only for SRKW detection; it is
`not_applicable` for call_species and is not a humpback negative.

**Sperm whale**: `unknown_eval` for every task; no performance claims. **MBARI**: `unlabeled_exploratory`.
