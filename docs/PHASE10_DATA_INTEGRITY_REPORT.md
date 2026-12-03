# Phase 10B: Dataset and Split Integrity Report

Date: 2026-12-03. Produced by `scripts/phase10_audit.py --stage data` (read-only). Evidence:
`outputs/reports/phase10/data_integrity.json`. Nothing in `data/` was modified.

## 1. Recordings

| Check | Result |
|---|---|
| Recording ids in manifest | 113, all unique (0 duplicates) |
| Files present | 113 / 113 (0 missing) |
| Files readable (libsndfile header) | 113 / 113 |
| Sample rate and channel count vs manifest | 0 mismatches |
| Duration vs manifest (tolerance 0.05 s) | 0 mismatches; all durations > 0 |
| File size vs manifest | 0 mismatches |
| sha256 vs manifest | 113 checked, 0 mismatches |

## 2. Splits

| Split | Recordings | Hours | Sources | Groups | Days | Sites |
|---|---|---|---|---|---|---|
| train | 54 | 4.179 | Pod.Cast 37, humpback 5, vessels 12 | 22 | 2017-08-29/30/31, 2017-09-27, 2019-07-05, 2021-10-28 | orcasound_lab |
| val | 26 | 1.124 | Pod.Cast 22, humpback 1, vessels 3 | 7 | 2017-08-31, 2017-09-27, 2019-07-05, 2021-10-03 | orcasound_lab |
| test | 23 | 1.290 | Pod.Cast 20, humpback 1, vessels 2 | 8 | 2017-08-30/31, 2017-09-27, 2019-07-05, 2021-10-26 | orcasound_lab |
| unknown_eval | 2 | 0.517 | sperm whale (unverified) 2 | 2 | 2018-03-31, 2018-04-01 | lime_kiln, orcasound_lab |
| unlabeled | 8 | 1.333 | MBARI 8 | 8 | 2016-2024 (monthly samples) | mars_monterey_bay |
| **total** | **113** | **8.444** | | **47** | | |

**Leakage checks.**
* Recording groups present in more than one split: **0**. Groups bundle recordings from the same session,
  and near-duplicates were merged in Phase 1.
* `data/manifests/splits.csv` (113 rows) agrees with the manifest for every recording.
* Window manifests whose window split differs from its recording's split: 0 of 12,107 (train_5s), 30,025
  (infer_5s), 5,844 (train_ast) and 29,444 (infer_ast).
* Embedding stores whose row split differs from its recording's split: 0 in all 14 stores (Perch, AST and PANNs
  per split, plus Perch inference). There are no duplicate window ids in any store.
* SRKW recording *days* are shared between splits (2017-09-27 and 2019-07-05 appear in train, val and test).
  Splits are grouped by recording session, not by day. Day-level independence is therefore **not** established
  for SRKW, and was reported as a limitation in Phases 4-6.
* Held-out sets stay separate: sperm-whale recordings only in `unknown_eval`, MBARI only in `unlabeled`.
  Neither enters any training reference (enforced by `anomaly/baseline.reference_mask`, which also raises on
  test rows; covered by tests).

**Test-label use (model selection).** Test embeddings can only be loaded with `allow_test=True`. Its call sites
are exactly:
* `scripts/phase5_run.py:305` (Phase 5 final test, after freezing);
* `scripts/phase7_run.py:1043, 1092` (Phase 7 final test, after freezing);
* this audit.

Phases 6 and 7 record `selected_on: validation only` in their hash-verified frozen configs. Phase 4B has no
test access. Disclosed exceptions, from earlier reports:
* the Phase 6 extraction check read test *embeddings* (not labels);
* Phase 7 amendment 1 was made after the validation grid, before any test access;
* Phase 8 explanations use test windows descriptively.

## 3. Annotations

| Kind | Rows | Meaning |
|---|---|---|
| Verified event annotation | 2,466 | human-verified interval (Pod.Cast SRKW `toothed_whale`, humpback Raven `baleen_whale`) |
| Uncertain / excluded | 118 | `?` regions (105), humpback `Whistle` (11), `Unknown_1` (2). Never used as ground truth |
| Recording-level weak label | 27 | no timestamps: vessel passages (17), sperm-whale (2, unverified), MBARI "unlabeled" (8) |

* All 2,611 annotation rows reference a recording in the manifest.
* 0 intervals with end ≤ start, negative or non-finite times; 0 intervals beyond the recording duration.

**Per split (verified events):**

| Split | SRKW | Humpback | Uncertain | Weak labels |
|---|---|---|---|---|
| train | 674 | 1,116 | 114 | vessel 12 |
| val | 145 | 16 | 0 | vessel 3 |
| test | 146 | 369 | 4 | vessel 2 |
| unknown_eval / unlabeled | 0 | 0 | 0 | sperm_whale_novel 2 / unlabeled 8 |

**Class distribution for the deployed task** (SRKW detection, labelled windows after the lp1.0 policy, from
10D):
* validation: 509 windows, 205 SRKW vs 304 verified SRKW-negative;
* test: 464 windows, 207 vs 257.

"Not-SRKW" here means SRKW-free Pod.Cast time, not a single species.

## 4. Licences

| Source | Recordings | Licence |
|---|---|---|
| Orcasound (Pod.Cast, humpback, vessels, sperm whale) | 105 | CC BY-NC-SA 4.0 (non-commercial, share-alike) |
| MBARI Pacific Sound | 8 | CC BY 4.0 |

## 5. Properties that cannot be established

* **Cross-site generalisation:** all labelled audio comes from one hydrophone site.
* **Day-level independence** for SRKW (see section 2).
* **Exhaustiveness of humpback annotations:** gaps between Raven selections are unannotated, not verified
  call-free. Phase 7 and 8 spectrograms show calls in such gaps.
* **Sperm-whale presence:** unverified (Phase 5 found no Perch evidence).

**Result: no integrity defect found. No data, label or split was changed.**
