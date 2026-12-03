# OceanSentinel Phase 1 report: dataset foundation

Date: 2026-11-30. Everything below was executed on the MSI laptop; numbers are copied from the generated
reports in `outputs/reports/dataset/` and `data/manifests/`.

## A. Phase 0 integration

Reused without duplication:
* `utils/config.py` (`load_config(overrides=["configs/datasets.yaml"])`), `utils/paths.py`, `utils/logging.py`,
  `utils/seed.py` via `scripts/_common.py`.
* `utils/storage.py`: `StorageMonitor.check_can_write()` guards every download. Extended with one new
  category (`metadata` = `data/manifests`) and the `data_manifests` path key.
* `data/audio_io.read_metadata` (header-only metadata) and `data/validation.validate_audio` (streamed
  signal stats) power the integrity audit. Allowed sample rates were extended with 20 kHz and 250/256 kHz
  (real hydrophone rates in the data).
* `utils/tracking.ExperimentRun` records each preparation run (`outputs/experiments/*phase1_dataset_prepare*`).

New modules (all in `src/oceansentinel/data/`): `download.py` (budget-checked, resumable downloads, S3
listing, byte-range WAV excerpts, safe tar extraction, verified WAV->FLAC), `sources/` (`orcasound.py`,
`mbari.py`, `common.py`), `manifest.py`, `taxonomy.py`, `integrity.py`, `duplicates.py`, `annotations.py`,
`splits.py`, `leakage.py`, `windows.py`, `stats.py`, `reports.py`, `prepare.py`, `pipeline_common.py`.
Scripts: `scripts/dataset_acquire.py`, `scripts/dataset_prepare.py`. Config: `configs/datasets.yaml`.
Docs: `docs/datasets/SOURCES.md`, `docs/datasets/TAXONOMY.md`, this file.

## B. Dataset research (details in docs/datasets/SOURCES.md)

| Source | Availability (checked today) | Licence | Usability |
|---|---|---|---|
| Watkins | Site redirects to maintenance page | Non-commercial, no reposting | Not usable today; mirrors not used |
| DeepShip | 63 WAV files public (732 MB, ~3 of 47 h); rest by e-mail | None stated (`license: null`) | Excluded |
| ShipsEar | Samples only; full set by e-mail request | Not stated | Excluded |
| MBARI Pacific Sound | Anonymous S3; byte ranges work | CC BY 4.0 | Unlabelled excerpts |
| Orcasound | Anonymous S3 | CC BY-NC-SA 4.0 | Main labelled source |

## C. Dataset selection

Selected Orcasound (Pod.Cast SRKW call sets x3, humpback set with Raven tables, 17 vessel passages,
2 sperm-whale recordings) and MBARI (8 x 10-min excerpts, 2016-2024, all seasons, day and night).
Excluded Watkins (inaccessible), DeepShip (unlicensed, mostly private), ShipsEar (request-only); reasons
are recorded in `configs/datasets.yaml -> excluded_sources`.

## D. Taxonomy (docs/datasets/TAXONOMY.md, data/manifests/label_mapping.csv)

Supervised: `baleen_whale` (humpback call types), `toothed_whale` (SRKW calls/buzzes/whistles),
`vessel` (boat/ship passages, recording-level). Held out: `sperm_whale_novel` (unknown_eval split only).
Unlabelled: MBARI. Not supported: background/ambient (no verified "ambient-only" labels) and other
biological sounds (no annotated data). Excluded labels: SRKW tag `?` (105), humpback `Whistle`/`Unknown_*` (13).

## E. Dataset statistics (measured)

| class | recordings | events | event s | audio h | groups | sites | MB |
|---|---|---|---|---|---|---|---|
| baleen_whale | 7 | 1501 | 1583.8 | 3.35 | 3 | orcasound_lab | 993 |
| toothed_whale | 68 | 965 | 1702.2 | 1.64 | 10 | orcasound_lab | 285 |
| vessel | 17 | 17 rec-level | n/a | 1.42 | 15 | orcasound_lab | 558 |
| sperm_whale_novel | 2 | 2 rec-level | n/a | 0.52 | 2 | lime_kiln, orcasound_lab | 107 |
| unlabeled (MBARI) | 8 | n/a | n/a | 1.33 | 8 | mars_monterey_bay | 97 |

Plus 11 Pod.Cast recordings that are fully annotated but contain no SRKW call (negatives).
Totals: 113 recordings, 2,611 annotation rows, 8.44 h of audio (corrected in Phase 2; an earlier version of this report said 9.6 h, which was an arithmetic error). Sources: Orcasound 105 recordings, MBARI 8.
Sample rates: 20 kHz (Pod.Cast), 44.1 kHz (humpback, vessels, 1 sperm), 250 kHz (1 sperm), 16 kHz (MBARI).

## F. Data quality (DATASET_QUALITY.md)

* 113/113 files decode; 0 corrupt, 0 empty, 0 unsupported, 0 duplicate filenames, 0 invalid metadata.
* Exact duplicates (file hash and decoded-audio hash): 0.
* **Near-duplicate found:** `OS_10_28_2021_1900_HB` (humpback, 12.5 MB) is contained in
  `OS_10_28_2021_18_54_00_` (correlation 0.995). Both kept, flagged, and forced into the same group.
* **Time overlaps (same site):** 5 pairs, e.g. vessel passages `Ship_2_3` and `Boat_19` overlap in time on
  2017-08-29 (the same audio may contain both vessels); consecutive humpback files overlap by < 1 s.
* **Pod.Cast stream overlap:** the SVeirs 30-min master and Round2 1-min chunks come from the same Unix
  stream id (1562340736); linked by session so they cannot straddle splits.
* Annotation findings: 118 uncertain labels, 26 overlaps of a valid call with an excluded `?` tag,
  19 duplicate events, 111 same-class overlaps (info). No invalid or out-of-range boundaries in the real data.
* Humpback label typos kept as original labels (e.g. `Asceding moan`, `Gunt`, `Chrip`, `Whuo`).
* 4 Pod.Cast float WAVs exceed full scale (> 1.0) and were kept as WAV instead of being clipped into FLAC.

## G. Splits (SPLITS_AND_LEAKAGE.md, data/manifests/splits.csv)

47 independent recording groups (union of: source session/stream, exact/near duplicates, same-site
time overlaps). Seed 1337; rerunning produced byte-identical `splits.csv` and `manifest.csv`.

| split | recordings | groups | hours | baleen events | toothed events | vessel recs | negative-only |
|---|---|---|---|---|---|---|---|
| train | 54 | 22 | 4.18 | 1116 | 674 | 12 | 8 |
| val | 26 | 7 | 1.12 | 16 | 145 | 3 | 1 |
| test | 23 | 8 | 1.29 | 369 | 146 | 2 | 2 |
| unknown_eval | 2 | 2 | 0.52 | (sperm whale) | | | |
| unlabeled | 8 | 8 | 1.33 | (MBARI) | | | |

All 11 leakage checks pass, including windows inheriting the recording split (11,207 metadata windows at
5 s / 2.5 s hop; 244 flagged `uncertain` because they touch excluded labels). **Cross-site evaluation is not
feasible**: every supervised class comes from one site (orcasound_lab); the code supports it once a second
site exists. Baleen has only 3 independent days, so val gets a small day (16 events).

## H. Testing

Full suite: **157 passed, 1 skipped (symlink test), 0 failed**. New Phase 1 tests: 29 (taxonomy, annotation
validation, duplicate/near-duplicate detection, windows, grouping, splits, reproducibility, leakage injection,
WAV parsing, FLAC conversion, safe extraction, downloader against a local HTTP server incl. resume, budget
refusal and byte-exact excerpts, readers and end-to-end preparation).
Bugs found and fixed: hash-shingle near-duplicate detection failed on sub-hop offsets (replaced with FFT
cross-correlation); stratified assignment could leave val/test without a class (added coverage rule);
SVeirs site spelling would have faked a second site (site aliases); negative-only files were dropped
(now negatives); uncertain `?` regions would have become negatives (window `uncertain` flag); a report syntax error.

## I. Storage

Downloaded 2.67 GB over the network; stored 1.94 GiB (FLAC). Budgeted project total 1.94 GiB of the 10 GiB
limit (target 8 GiB); remaining 8.06 GiB. The `.venv` (4.29 GiB) is reported separately as agreed.
No temporary files remain (`cache/` is empty).

## J. Optimization

* Byte-range excerpts for MBARI: 97 MB stored instead of 8 x 4.1 GB day files.
* FLAC: vessels 900 MB -> 558 MB, sperm whale 189 MB -> 107 MB (lossless); float Pod.Cast audio stored as
  24-bit FLAC (measured max error 6e-8).
* Header-only metadata; streamed statistics; threaded audit (11 s for 113 files).
* Near-duplicate search restricted to same-site/same-source pairs: 5,385 pairs in 4.2 s.

## K. Problems and limitations

* One site and one species per supervised class: models will not generalise claims beyond Orcasound Lab.
* Vessel labels are recording-level and weak; sperm-whale presence is unverified per file.
* Licence CC BY-NC-SA: non-commercial use and share-alike for derived data.
* Watkins not available today; DeepShip/ShipsEar need author contact.

## L. Completion checklist

| Requirement | Status |
|---|---|
| Inspect Phase 0 implementation | Completed and verified |
| Research 5 sources | Completed and verified (Watkins blocked by outage) |
| Comparison and selection | Completed and verified |
| Taxonomy and label mapping | Completed and verified |
| Recording-level manifest | Completed and verified |
| Integrity and quality audit | Completed and verified |
| Duplicate / near-duplicate detection | Completed and verified |
| Annotation validation | Completed and verified |
| Leakage-safe splits | Completed and verified |
| Cross-site evaluation | Blocked (single site in available data) |
| Leakage verification | Completed and verified |
| Selective, budgeted downloads | Completed and verified |
| Window-ready metadata | Completed and verified |
| Storage report | Completed and verified |
| Tests | Completed and verified |

## M. Phase 2 readiness

Ready for preprocessing. Phase 2 must: resample from 16/20/44.1/250 kHz per backbone; downmix the stereo
humpback and vessel files; drop `uncertain` windows from negatives; handle recording-level vessel labels
(multiple-instance or clip-level training); and report results as Orcasound-Lab-only.
