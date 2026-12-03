# Splits and leakage verification

Independent recording groups: 47

## Split overview

| split | recordings | groups | hours | sites | negative-only recordings |
|---|---|---|---|---|---|
| test | 23 | 8 | 1.289 | orcasound_lab | 2 |
| train | 54 | 22 | 4.176 | orcasound_lab | 8 |
| unknown_eval | 2 | 2 | 0.517 | lime_kiln, orcasound_lab | 0 |
| unlabeled | 8 | 8 | 1.333 | mars_monterey_bay | 0 |
| val | 26 | 7 | 1.123 | orcasound_lab | 1 |

## Class units per split

| split | class | label units | event seconds |
|---|---|---|---|
| test | baleen_whale | 369 | 334.4 |
| test | toothed_whale | 146 | 270.3 |
| test | vessel | 2 | 0.0 |
| train | baleen_whale | 1116 | 1220.4 |
| train | toothed_whale | 674 | 1150.8 |
| train | vessel | 12 | 0.0 |
| unknown_eval | sperm_whale_novel | 2 | 0.0 |
| unlabeled | unlabeled | 8 | 0.0 |
| val | baleen_whale | 16 | 28.3 |
| val | toothed_whale | 145 | 280.6 |
| val | vessel | 3 | 0.0 |

## Notes

- cross-site: 'baleen_whale' recorded at 1 site(s); infeasible
- cross-site: 'toothed_whale' recorded at 1 site(s); infeasible
- cross-site: 'vessel' recorded at 1 site(s); infeasible

## Leakage checks

| check | result | detail | violations |
|---|---|---|---|
| every_recording_assigned | PASS |  | 0 |
| group_single_split | PASS |  | 0 |
| session_single_split | PASS |  | 0 |
| file_hash_single_split | PASS |  | 0 |
| exact_audio_pairs_single_split | PASS | 0 pair(s) checked | 0 |
| near_duplicate_pairs_single_split | PASS | 1 pair(s) checked | 0 |
| time_overlap_pairs_single_split | PASS | 5 pair(s) checked | 0 |
| unknown_holdout_not_in_supervised_splits | PASS |  | 0 |
| unlabeled_not_in_supervised_splits | PASS |  | 0 |
| windows_inherit_recording_split | PASS | {'val': 1608, 'test': 1847, 'train': 5997, 'unknown_eval': 743, 'unlabeled': 1912} windows (5.0s, hop 2.5s); 244 flagged uncertain | 0 |
| cross_site_sites_disjoint | PASS | no cross-site split | 0 |
