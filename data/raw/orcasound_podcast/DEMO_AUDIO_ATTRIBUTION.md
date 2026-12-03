# Demo audio: attribution and licence

This repository publishes **six** 61-second recordings from the Orcasound Pod.Cast labelled dataset so that
the public dashboard can play audio and draw spectrograms. The full dataset (113 recordings, 1.94 GB) is
**not** in the repository; recreate it with `scripts/dataset_acquire.py` and `scripts/dataset_prepare.py`.

| File | Split | Size |
|---|---|---|
| `OrcasoundLab07052019_PodCastRound2/audio/1562337136_0005.flac` | val | 2.7 MB |
| `OrcasoundLab07052019_PodCastRound2/audio/1562337136_000c.flac` | val | 3.0 MB |
| `OrcasoundLab09272017_Test/audio/OS_9_27_2017_08_30_00__0001.flac` | val | 2.7 MB |
| `OrcasoundLab07052019_PodCastRound2/audio/1562344334_0005.flac` | test | 3.0 MB |
| `OrcasoundLab07052019_PodCastRound2/audio/1562344334_000c.flac` | test | 3.0 MB |
| `OrcasoundLab07052019_PodCastRound2/audio/1562344334_000d.flac` | test | 3.0 MB |

* **Source:** Orcasound, Pod.Cast labelled detection data (`acoustic-sandbox` bucket; exact URLs per file in
  `data/manifests/recordings.csv`, column `source_url`). Recorded at the Orcasound Lab hydrophone.
* **Licence:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0),
  <https://creativecommons.org/licenses/by-nc-sa/4.0/>. Licence recorded per file in
  `data/manifests/recordings.csv` (column `license`) and verified in Phase 1 (`docs/datasets/SOURCES.md`).
* **Attribution:** "Orcasound Pod.Cast data, Orcasound (orcasound.net), CC BY-NC-SA 4.0."
* **Changes:** the original 32-bit float WAV files were stored as 24-bit FLAC in Phase 1 (measured maximum
  sample error 6e-8, `docs/PHASE1_REPORT.md`); no other change. SHA-256 of each FLAC is in
  `data/manifests/recordings.csv` (column `sha256`).
* **Use:** non-commercial research and education only. Redistribution of these clips must keep this
  attribution and the same licence. The project's own code licence does not apply to these recordings.
