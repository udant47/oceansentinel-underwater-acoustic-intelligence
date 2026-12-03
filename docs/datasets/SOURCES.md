# Dataset source investigation and comparison

Investigated 2026-11-30 from the MSI laptop. "Verified" means I fetched the page, the bucket listing or
the file myself on that date; anything else is marked as reported (from a paper or registry) or unknown.

## A. Watkins Marine Mammal Sound Database (WHOI)

* **Availability: currently not accessible.** `cis.whoi.edu/science/B/whalesounds/*` and
  `whoicf2.whoi.edu/...` both 302-redirect to `maintenance.whoi.edu` ("Site Under Maintenance") (verified).
* **Terms (from WHOI's About page via search results; page itself unreachable today):** free download for
  personal or academic, non-commercial use; reposting on third-party websites is not permitted; credit
  "Watkins Marine Mammal Sound Database, Woods Hole Oceanographic Institution".
* Because reposting is not permitted, third-party mirrors (e.g. Kaggle uploads) were **not** used.
* Reported content: ~60 marine mammal species, short "cuts" with species-level labels, metadata coded per
  WHOI Tech. Report 92-31; recordings span decades and many sample rates. Event timestamps are not provided
  (clip-level labels), so it suits clip classification, not event detection.
* **Decision: excluded for now; re-check later.** It is the best candidate to add species diversity
  (more baleen and toothed species, other sites) once the site is back.

## B. DeepShip

* GitHub `irfankamboh/DeepShip` (verified via the GitHub API): folders Cargo/Passengership/Tanker/Tug with
  **63 WAV files, 732 MB** in total (Cargo 12, Passengership 20, Tanker 28, Tug 3). README: the full set is
  47 h 04 min from 265 ships, recorded 2016-05-02 to 2018-10-04 at the Strait of Georgia delta node; the
  remainder is available only by e-mailing the author.
* **Licence: none.** The repository has `license: null` (verified); no data licence is stated, so no reuse
  rights are granted.
* Labels are vessel *type* (4 classes) at recording level; single site; no event times.
* **Decision: excluded** (no licence, mostly not public, and a vessel-type task rather than our
  "vessel present" class).

## C. ShipsEar

* `atlanttic.uvigo.es/underwaternoise/` is reachable (verified). The page offers a few sample files and
  states: "To get full access to the database please send a request to the email contact below."
* Reported: 90 recordings, 11 vessel types (+ background noise) recorded in Vigo, Spain, with rich metadata
  (hydrophone gain/depth, distance, wind, AIS link).
* **Decision: excluded** (full access requires e-mailing the authors, which I did not do on your behalf;
  licence terms not published on the page). Worth requesting if vessel-type classification becomes a goal.
* DeepShip vs ShipsEar: both are vessel-*type* datasets with incompatible class sets (4 commercial types vs
  11 mixed types incl. small boats); they should not be merged into one label space.

## D. MBARI Pacific Sound

* AWS Open Data, bucket `pacific-sound-16khz` (verified listing): one WAV per UTC day,
  `YYYY/MM/MARS-YYYYMMDDT000000Z-16kHz.wav`, 4,147,200,332 bytes each, **16 kHz, 24-bit, mono** (header
  verified), from 2015-07-28 to at least 2025-04 (first keys per year verified). Also 2 kHz and 256 kHz buckets.
* **Licence: CC BY 4.0** (AWS registry and MBARI pages). Hydrophone: MARS cabled observatory, Monterey Bay.
* **Partial access verified:** S3 honours HTTP Range (206 Partial Content), so excerpts can be read without
  downloading the 4 GB day file. Implemented in `Downloader.wav_excerpt`.
* No annotations in the bucket. **Use: unlabelled data** for anomaly detection, long timelines and
  domain-shift checks; never as supervised or "ambient" ground truth.

## E. Orcasound

* AWS Open Data, bucket `acoustic-sandbox` (verified listing, 30 top-level prefixes). **Licence:
  CC BY-NC-SA 4.0** (AWS registry entry; Orcasound wiki). Non-commercial and share-alike: derived datasets
  must keep the same licence; fine for this research project, not for commercial use.
* Useful, verified collections:
  * `labeled-data/detection/` Pod.Cast SRKW call annotations: TSVs of positive segments (start, duration,
    location, date, stream id), archives 95 MB-5.5 GB. Audio is 20 kHz 32-bit float WAV, 60 s chunks
    (plus one 30-min file in the SVeirs set). Files with no positives are marked by a 0-0.01 s row.
  * `humpbacks/Emily-Vierling-Orcasound-data/Em_HW_data/` 7 FLAC files (993 MB) with Raven selection tables
    (begin/end time, frequency band, call type), annotator Emily Vierling (README Dec 2021), Orcasound Lab.
  * `2017_8_VesselsAndWavS/LaurenFiles/` 17 vessel-passage folders (Boat_*, Ship_*), 77 five-minute WAVs
    (44.1 kHz, 16-bit, stereo), photos with timestamps, range/azimuth tables. Recording-level labels only.
  * `2018-sperm-whale-Yukusam/raw/` 6 x 30-min Orcasound Lab WAVs (44.1 kHz mono) and one Lime Kiln file
    (250 kHz, 60 s). No annotations; presence implied only by the folder name.
  * Live/archived HLS streams (`audio-orcasound-net`) exist but are unannotated.

## Systematic comparison

| Criterion | Watkins | DeepShip | ShipsEar | MBARI | Orcasound |
|---|---|---|---|---|---|
| Availability today | No (maintenance) | Partial (63 files) | Samples only | Yes | Yes |
| Access | Web (down) | GitHub + e-mail | E-mail request | Anonymous S3 + Range | Anonymous S3 |
| Licence | Non-commercial, no reposting | None stated | Not stated | CC BY 4.0 | CC BY-NC-SA 4.0 |
| Usable labelled examples (for us) | 0 today | 63 recordings (unlicensed) | 0 | 0 (unlabelled) | 1000s of events |
| Class diversity | High (species) | 4 vessel types | 11 vessel types | n/a | SRKW, humpback, vessels, sperm whale |
| Annotation granularity | Clip | Recording | Recording | None | Event (SRKW, humpback); recording (vessels) |
| Sample rates | Varied | 32 kHz (reported) | 52.7 kHz (reported) | 16 kHz | 20 / 44.1 / 250 kHz |
| Sites | Many | 1 | 1 | 1 | Orcasound Lab (+1 Lime Kiln file) |
| Event detection | Poor | Poor | Poor | Unlabelled | Good (SRKW, humpback) |
| Anomaly detection | Limited | Limited | Limited | Good (long, unlabelled) | Moderate |
| Storage for our selection | n/a | n/a | n/a | ~0.2 GB | ~2.5 GB |

## Selection

Selected: **Orcasound** (SRKW Pod.Cast sets, humpback set, vessel passages, sperm-whale recordings) and
**MBARI Pacific Sound** (8 x 10-min excerpts across 2016-2024 and seasons). Exact objects are listed in
`configs/datasets.yaml`; every downloaded byte is in `data/manifests/download_ledger.jsonl`.

The honest consequence: supervised data come from **one site (Orcasound Lab)** and few independent
sessions per class, so cross-site evaluation is not supported by the current selection (see TAXONOMY.md and
the split report).
