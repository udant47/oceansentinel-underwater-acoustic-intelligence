# Evaluation strategy (Phase 4A)

* **Unit of independence** = Phase 1 recording group (session/stream, merged with duplicates and time
  overlaps). Windows of a group never appear in both a training and a held-out fold (asserted in code).
* **Test split isolation**: `train/data.load_dev` raises `TestSetAccessError` for `test`; the audit reads test
  *metadata only*. Thresholds, models and hyperparameters were chosen without test data.
* **Model selection** (per backbone x task): `StratifiedGroupKFold` (5 folds, seed 1337) on **train** only;
  criterion = out-of-fold PR-AUC; candidates within 0.005 PR-AUC of the best are treated as ties and the simplest
  family wins (logistic regression < linear SVM < MLP). The selected model is refit on all train and evaluated
  **once** on val.
* **Thresholds**: max-F1 on out-of-fold train scores, restricted to [0.05, 0.95]; per-fold best thresholds are
  reported as a stability check; val metrics are also reported at 0.5.
* **Uncertainty**: percentile bootstrap (2,000 replicates) over **groups**, never windows; replicates lacking a
  class are skipped; no interval is reported when a class has fewer than 2 groups in the evaluated set.
* **Paired comparisons** only on identical evaluation units (Perch vs PANNs windows; all backbones at recording
  level for vessels); AST uses 10.24 s windows, so window-level Perch-vs-AST differences are not paired.

## What the data can support (independent groups)

| Task | Train groups (pos / neg) | Val groups (pos / neg) | Grouped CV feasible? |
|---|---|---|---|
| srkw_detection | 3 / 10 | 3 / 4 | yes, but only 3 positive groups: 3 of 5 folds contain positives |
| call_species | humpback 1 / SRKW 3 | humpback 1 / SRKW 3 | **no** for humpback (one day); pre-registered default model, val = one humpback day |
| vessel_recording | 11 / 11 (recordings 12 / 42) | 2 / 5 (3 / 23) | yes; weak negatives |
| humpback_detection | - | - | **not supported** (no verified negatives) |

Recording days: all SRKW data come from **two days** (2017-09-27, 2019-07-05) that occur in every split, so the
splits are session-separated, not day-separated. A leave-one-day-out check on dev data is reported in the leakage
analysis. Humpback: one day per split.

## Phase 4B/4C rules carried forward
1. Keep train-only grouped CV for selection; touch val once per pre-registered configuration family.
2. Report group counts next to every metric; no interval when a class has < 2 groups.
3. Prefer day-level held-out checks where two or more days exist.
4. Test split: evaluated once, at the end, with frozen thresholds.
