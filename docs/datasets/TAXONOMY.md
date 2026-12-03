# Classification taxonomy (Phase 1)

The proposed six classes were checked against the annotations that actually exist in the accessible
sources. Only classes backed by verified labels are supervised.

| Proposed class | Decision | Evidence |
|---|---|---|
| Baleen whale | **Supervised: `baleen_whale`** | Humpback calls with Raven start/end times (Orcasound, Emily Vierling). Humpback is the only baleen species available. |
| Toothed whale & dolphin | **Supervised: `toothed_whale`** | Southern Resident killer whale calls/buzzes/whistles with start/end times (Pod.Cast, SVeirs). Killer whale is the only toothed species with event labels. |
| Vessel & ship noise | **Supervised: `vessel`** (weak) | 17 documented vessel passages (boat/ship), recording-level labels only. |
| Background / ambient | **Not supervised** | No source labels "ambient only" audio. Gaps between annotated SRKW calls mean "no SRKW call annotated", not "ambient" (vessels or other sounds can be present). MBARI is unlabelled. |
| Other biological (fish, shrimp) | **Not supported** | No accessible annotated fish or snapping-shrimp data among the candidates. |
| Unknown | **Held out, not a class** | Sperm whale recordings (`sperm_whale_novel`) are kept in a separate `unknown_eval` split and never used for training, validation or the normal test. |

## Label mapping (original -> mapped)

The full table generated from the data is `data/manifests/label_mapping.csv`. Rules (configs/datasets.yaml):

* Pod.Cast `SRKWs`/`SRKW_call` (TSVs without a tag) -> `toothed_whale`.
* SVeirs free-text tags: `call`, `call (Sxx)`, `call (Sxx?)` -> `toothed_whale` (the S-number is the SRKW call
  type; a `?` there questions the call *type*, not the species); `buzz`, `HF buzz`, `whistle` -> `toothed_whale`.
  Typos `c all`, `ca ll`, `cal'`, `cll` are matched to `call` and marked
  `human_verified_label_normalized`. Tag `?` -> **excluded** (`human_uncertain`).
* Humpback call types (Moan, Grunt, Upsweep, Shriek, Buzz, Whup, ...) -> `baleen_whale`.
  `Whistle` and `Unknown_*` -> **excluded** as uncertain (humpbacks are not known to whistle; these may be
  other species).
* Vessel folders `Boat_*` -> original `boat_passage`, `Ship_*` -> `ship_passage`; both -> `vessel`.
* Sperm whale recordings -> `sperm_whale_novel` (unknown-holdout).
* MBARI -> `unlabeled`.

Original labels are always kept in `original_label`; mapping only fills `mapped_label`.

## Known weaknesses

* **One species per supervised class.** The model would learn "humpback vs SRKW vs vessel at Orcasound
  Lab", not "baleen vs toothed whales" in general. Reports must say so.
* **Severe imbalance** in event counts (see DATASET_STATISTICS.md) and different label granularity
  (events vs recording-level for vessels).
* **Single site** for all supervised classes: no cross-site evaluation is possible yet.
* Vessel labels are recording-level: a 5-min file from a passage may contain stretches where the vessel is
  inaudible.
