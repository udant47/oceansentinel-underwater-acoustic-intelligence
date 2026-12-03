# Dataset statistics (measured)

## Per class

| class | role | recordings | events | rec-level labels | event s | audio h | groups | sites | sources | MB |
|---|---|---|---|---|---|---|---|---|---|---|
| baleen_whale | supervised | 7 | 1501 | 0 | 1583.8 | 3.349 | 3 | orcasound_lab | orcasound_humpback | 993.2 |
| sperm_whale_novel | unknown_holdout | 2 | 0 | 2 | 0 | 0.517 | 2 | lime_kiln, orcasound_lab | orcasound_sperm_whale | 106.9 |
| toothed_whale | supervised | 68 | 965 | 0 | 1702.16 | 1.64 | 10 | orcasound_lab | orcasound_podcast | 285.1 |
| unlabeled | unlabeled | 8 | 0 | 8 | 0 | 1.333 | 8 | mars_monterey_bay | mbari_pacific_sound | 97.3 |
| vessel | supervised | 17 | 0 | 17 | 0 | 1.418 | 15 | orcasound_lab | orcasound_vessels | 557.9 |

## Annotation confidence per class

| class | confidence counts |
|---|---|
| baleen_whale | {'human_verified': 1501} |
| sperm_whale_novel | {'recording_level_weak': 2} |
| toothed_whale | {'human_verified': 961, 'human_verified_label_normalized': 4} |
| unlabeled | {'none': 8} |
| vessel | {'recording_level_weak': 17} |

## Original labels per class

| class | original label counts |
|---|---|
| baleen_whale | {'Whup': 223, 'Grunt': 214, 'Ascending moan': 190, 'Moan': 168, 'Growl': 132, 'Chirp': 101, 'Upsweep': 84, 'Shriek': 78, 'Buzz': 62, 'Descending moan': 50, 'Cry': 38, 'Trumpet': 35, 'Bellow': 33, 'Creak': 30, 'Pop': 29, 'Thwop': 15, 'Vibrate': 4, 'Harmonica': 3, 'Sigh': 2, 'whup': 1, 'Piccalo': 1, 'Downsweep': 1, 'Asceding moan': 1, 'Whuo': 1, 'Knock': 1, 'Bark': 1, 'Ascening moan': 1, 'Gunt': 1, 'Chrip': 1} |
| sperm_whale_novel | {'sperm_whale_present_recording_level': 2} |
| toothed_whale | {'SRKW_call': 547, 'call': 336, 'buzz': 14, 'call (S16)': 12, 'call (S7)': 9, 'call (S10)': 5, 'call (S3)': 5, 'call (S17)': 5, 'call (S4)': 4, 'call (S10?)': 4, 'call (S6?)': 3, 'whistle': 3, 'call (S36?)': 2, 'call (S40?)': 2, 'call (S17?)': 2, 'call (S37)': 2, 'HF buzz': 2, 'ca ll': 1, 'c all': 1, 'call (S7?)': 1, 'call (S9)': 1, 'call (S16?)': 1, 'call (S36)': 1, 'cll': 1, "cal'": 1} |
| unlabeled | {'unlabeled': 8} |
| vessel | {'boat_passage': 15, 'ship_passage': 2} |

## Per source

| source | recordings | hours | MB | sample rates | channels | sites | licence |
|---|---|---|---|---|---|---|---|
| mbari_pacific_sound | 8 | 1.333 | 97.3 | {16000: 8} | {1: 8} | {'mars_monterey_bay': 8} | CC BY 4.0 |
| orcasound_humpback | 7 | 3.349 | 993.2 | {44100: 7} | {2: 6, 1: 1} | {'orcasound_lab': 7} | CC BY-NC-SA 4.0 |
| orcasound_podcast | 79 | 1.827 | 319.5 | {20000: 79} | {1: 79} | {'orcasound_lab': 79} | CC BY-NC-SA 4.0 |
| orcasound_sperm_whale | 2 | 0.517 | 106.9 | {250000: 1, 44100: 1} | {1: 2} | {'lime_kiln': 1, 'orcasound_lab': 1} | CC BY-NC-SA 4.0 |
| orcasound_vessels | 17 | 1.418 | 557.9 | {44100: 17} | {2: 17} | {'orcasound_lab': 17} | CC BY-NC-SA 4.0 |
