# Phase 8 Report: Explainable AI, Model Interpretability and Acoustic Evidence

Date: 2026-12-02. Status: complete. Phase 9 not started.

## Summary

* **Graph inspected before choosing methods.**
  * The deployed Perch 2.0 SavedModel is a jax2tf conversion **without gradients**. TensorFlow raises "The
    jax2tf-converted function does not support gradients", so Integrated Gradients and Grad-CAM through
    Perch are impossible.
  * Perch does expose `spatial_embedding` (16 time × 4 frequency × 1536). The embedding equals its exact mean
    (max diff 9e-8), and the SRKW head is linear. The logit therefore decomposes exactly over Perch's own
    spatial grid ("Perch-CAM": completeness error ≤ 6e-7).
* **Primary attribution method: time-frequency occlusion through the whole deployed pipeline.**
  * Regions are masked in the STFT of the 32 kHz input and the result goes through normalisation, Perch and
    the head.
  * Deletion: removing the top-ranked cells drops p(SRKW) faster than a random order for 94 % of the 48
    positive windows (AUC 0.53 vs 0.85). Insertion: beats random for 79 %.
  * The maps are stable under +6 dB gain (Spearman 1.00) and 30 dB white noise (0.92). They change almost
    completely when the head weights are randomised (0.08), as a faithful map should.
* **Perch-CAM is exact for the head but not a reliable time-frequency map.** It agrees with occlusion at chance
  level (rank correlation ≈ 0). It wins deletion (96 %) but loses insertion (29 %). It keeps much of its
  structure under head randomisation (0.33), because Perch's spatial cells have wide receptive fields: a
  pure tone changes all 4 frequency cells. It is reported, not used for localisation.
* **Integrated Gradients was run on the AST challenger**, which is differentiable.
  * Completeness error 0.02 % (noise-floor baseline). Deletion AUC 0.76 vs 0.93 random.
  * Cascading randomisation drops the map correlation to 0.37 (last 4 layers) and 0.02 (all 12 layers).
  * The maps depend on the baseline (zero vs noise floor: rank correlation 0.52).
* **Humpback confused with SRKW (all evidence is descriptive; none of it shows biological causality).**
  * Most humpback test call windows get p(SRKW) ≥ 0.5 (729 of the call-overlapping windows), but the Phase 5
    open-set rule rejects most of them as unfamiliar.
  * The 104 that stay `known_positive` sit just under the 0.640 threshold: 82 within 0.05 of it.
  * Occlusion puts the positive evidence for humpback false alarms in the 0.4-0.9 kHz, 1.7-4.5 kHz and
    7-10.6 kHz bands, overlapping the SRKW calls' strongest band (2.9-4.5 kHz). Only 46 % of the positive
    evidence lies inside the annotated humpback call, against 41 % expected by chance. For true SRKW calls
    it is 86 % inside the call (chance 75 %).
  * Humpback calls that are predicted SRKW are higher in frequency than those that are not (dominant
    1.1 kHz vs 0.7-0.9 kHz), approaching the SRKW range (1.4-2.1 kHz). They are still shorter and sweep less
    than SRKW calls.
* **Anomaly explanations reproduce Phase 7 exactly** (max score difference 1.5e-5).
  * Each explanation lists the 20 nearest background windows with recording, label, chain, day, level and QC.
  * A documented rule labels the likely driver. MBARI windows come out as *recording-condition differences*:
    the 16 kHz chain is absent from the baseline, 0 % of neighbours share it. Test humpback windows show
    -10 to -13 dB level differences from their neighbours.
* **Event explanations reproduce all Phase 6 events** (37 val, 59 test) and diagnose every error and missed
  bout. On test, 34 of 59 event starts are cut by a `potentially_unfamiliar` window. The leading cause of
  missed test bouts is runs shorter than the 3-window minimum (14 of 33).

## A. Actual architecture inspected

| Component | File | Structure | Gradients |
|---|---|---|---|
| Perch 2.0 backbone | `checkpoints/perch/perch_v2_cpu` (SavedModel) | in (N, 160000) at 32 kHz after perch-hoplite normalisation; out `embedding` (N, 1536), `spatial_embedding` (N, 16, 4, 1536), `spectrogram` (N, 500, 128), `label` (N, 14795) | **no** (jax2tf without gradients) |
| Perch front end | inside the SavedModel | 128-bin mel, measured with tones as HTK mel 60-16,000 Hz, 10 ms frames | n/a |
| SRKW head (deployed) | `outputs/models/phase4b/perch_srkw_selected.joblib` | StandardScaler + L2 logistic regression on the frozen embedding, temperature T = 1.6015 (Phase 5 policy file) | linear |
| Open-set policy | `outputs/models/phase5/openset_policy.joblib` | kNN-1 cosine to 1,478 train Pod.Cast windows (thr 0.640), then low-confidence band 0.5 ± 0.2225, then 0.5 | n/a |
| Event segmentation | Phase 6 frozen config (sha a5438ccc...) | positive runs ≥ 3, no bridging, low-confidence edges, 2 s shrink | n/a |
| Anomaly detector | Phase 7 frozen config (sha 846e5a23...) | kNN k = 20 Euclidean on standardised Perch, `extended_background` (2,186 train windows), thr 53.16 | n/a |
| AST challenger | `checkpoints/ast` + `ast_srkw_selected.joblib` | Kaldi fbank (1024 × 128, 16 kHz, 10.24 s) → ViT (12 layers, `model.layers`) → pooler (768) → logistic regression | **yes** |
| PANNs CNN14 | `embed/panns_cnn14.py` | conv blocks: Grad-CAM would be possible | yes, but not used in any decision |

**Methods selected.**
* STFT occlusion (primary) and Perch-CAM (exact head decomposition) for Perch.
* Integrated Gradients for AST.
* Example-based nearest neighbours for anomalies.
* Rule traces for the open-set policy and the event segmentation.

**Methods rejected.**
* Integrated Gradients and Grad-CAM on Perch: no gradients.
* Grad-CAM on AST: it is a transformer, with no convolutional feature maps beyond the patch projection.
* Grad-CAM on PANNs: it would explain a reference-only model that makes no OceanSentinel decision. Not
  justified.
* Maximum-softmax and energy as open-set explanations: Phase 5 showed they only rank "SRKW-ness" for this
  binary head. They are reported for context only.

## B. Implementation

* `src/oceansentinel/xai/`
  * `regions.py`: STFT masker with zero, noise-floor and local-mean fills, and the time × mel-band grid.
  * `perch.py`: exact linear head, Perch-CAM and batched Perch runner.
  * `faithfulness.py`: orders, deletion and insertion steps, AUC, rank similarity, top-k overlap.
  * `ast_ig.py`: AST IG, baselines, cascading randomisation.
  * `explain.py`: open-set rule trace, kNN neighbours and anomaly drivers, event boundary and error diagnosis.
  * `acoustics.py`: call descriptors.
* `configs/xai.yaml`
* `scripts/phase8_perch.py`, which runs in the TensorFlow env and is resumable.
* `scripts/phase8_run.py`: stages select, openset, anomaly, events, ast_ig, acoustics, summary, figures.
* Outputs: `outputs/phase8/{examples.json, attributions/, explanations/, figures/}` and
  `outputs/reports/phase8/phase8_results.json`.

No model, checkpoint, embedding, label, split or Phase 5-7 threshold was changed.

**Example selection.** Categories and counts were fixed in `configs/xai.yaml` before any attribution was
computed, with a seeded random choice inside each category. That gives 74 windows (24 val, 50 test):
* SRKW true positives and misses
* Pod.Cast false positives
* background
* humpback calls predicted SRKW (accepted or rejected as unfamiliar)
* humpback calls predicted negative
* humpback gap false positives
* vessel false positives

Category pools are in `phase8_results.json`. Validation was used to compare fill methods; test examples are
descriptive only.

## C. Classification explanations (Perch)

**Sanity.**
* Reproduced p versus Phase 6: max |Δp| 0.021, from fp16 embedding storage.
* STFT round-trip: max |Δlogit| 1e-4. CAM completeness: ≤ 6e-7.
* Tone and burst alignment: 8 of 8 tones land in the expected mel band, and 4 of 4 bursts in the expected time
  cell ±1.
* No NaN anywhere (checked per array). Labels are never inputs to a map; annotations are used only
  afterwards to evaluate "evidence inside the call".

**Fill choice (validation; noise floor pre-registered).**

| Fill | Mean abs logit effect per cell | Deletion AUC own order | Deletion AUC random | Rank correlation with noise floor |
|---|---|---|---|---|
| noise_floor (selected) | 0.93 | 0.57 | 0.87 | 1 |
| zero | 1.45 | 0.40 | 0.82 | 0.61 |
| local_mean | 0.37 | 0.47 | 0.88 | 0.47 |

Zero filling has the largest effects because it creates spectral holes, an unnatural input. Local-mean
changes the least. Noise floor is between them and replaces a region with that window's own background.
Limitation: a stationary tone (for example a vessel line) *is* the noise floor, so noise-floor occlusion
cannot remove it (shown in a unit test).

**Faithfulness (Perch, 48 windows with p ≥ 0.5; 16-step curves; random = 2-3 seeded orders).**

| Map | Deletion AUC (lower is better) | Beats random | Insertion AUC (higher is better) | Beats random |
|---|---|---|---|---|
| STFT occlusion | 0.53 | 94 % | 0.92 | 79 % |
| Perch-CAM | 0.49 | 96 % | 0.78 | 29 % |
| random order | 0.85 | | 0.87 | |

* Deleting the top 12.5 % of occlusion cells usually pushes p below 0.3. In fig2, a humpback window goes from
  p 0.80 to 0.017, against 0.91 for a random deletion.
* The occlusion deletion curve rises again after about 30 % of cells are removed. With much of the window
  replaced by noise floor the input becomes unnatural; this is a known deletion-test artefact.
* Head-randomisation sanity: occlusion maps change almost completely (median Spearman 0.08), CAM maps only
  partly (0.33).
* Stability (8 val windows): gain +6 dB gives 1.00 for both maps (Perch normalisation). White noise at 30 dB
  gives 0.99 (CAM) and 0.92 (occlusion).
* Runtime: about 27 s per window on CPU (about 300 Perch passes). The full 74-window run took 47 min in two
  parts because of a session restart; peak RSS 2.8 GB.

**Where the evidence is** (median positive evidence share inside the annotated call vs share of call cells):

| Category | Occlusion | CAM | Chance |
|---|---|---|---|
| test SRKW true positive | 0.86 | 0.84 | 0.75 |
| val SRKW true positive | 0.69 | 0.72 | 0.66 |
| test humpback call predicted SRKW | 0.46 | 0.67 | 0.41 |
| test humpback call rejected as unfamiliar | 0.39 | 0.57 | 0.34 |

## D. Humpback vs SRKW investigation

* **Scale.** On test, 729 humpback call windows have p ≥ 0.5 but are `potentially_unfamiliar`. 68 are
  `known_positive` and overlap a call by ≥ 0.5 s; 20 are `known_positive` on gaps; 45 call windows are
  negative.
* **The open-set step is what stops most confusions.** Of the 104 `known_positive` humpback windows, 82 are
  within 0.05 below the unfamiliarity threshold (fig5). The accepted confusions are borderline cases, not
  confident in-distribution matches.
* **Band evidence** (median logit drop when one band is removed; test; fig3):

| Band (kHz) | 0-0.4 | 0.4-0.9 | 0.9-1.7 | 1.7-2.9 | 2.9-4.5 | 4.5-7.0 | 7.0-10.6 | 10.6-16 |
|---|---|---|---|---|---|---|---|---|
| SRKW true positive | 1.1 | -0.2 | -4.1 | -1.0 | **8.4** | -2.2 | 4.8 | -0.1 |
| humpback call predicted SRKW | 2.0 | 3.1 | 1.2 | 3.0 | **3.3** | -4.1 | 3.4 | 1.1 |
| humpback call predicted negative | 3.2 | 1.7 | 2.6 | 1.2 | 1.5 | -5.1 | 3.2 | 1.9 |

  SRKW detections rest mainly on 2.9-4.5 kHz and 7-10.6 kHz. Humpback false alarms collect smaller positive
  evidence spread over many bands, including the SRKW key band. The 4.5-7 kHz band counts *against* SRKW in
  every category.
* **Call acoustics** (annotated calls; signal processing; IQR in `phase8_results.json`; fig3):

| | SRKW calls (test, predicted positive, n = 117) | humpback calls predicted SRKW (n = 30) | humpback predicted SRKW but unfamiliar (n = 120) | humpback predicted negative (n = 5 + 40) |
|---|---|---|---|---|
| dominant frequency (median) | 1.44 kHz | 1.14 kHz | 0.69 kHz | 0.72-0.86 kHz |
| spectral centroid | 2.97 kHz | 1.93 kHz | 1.75 kHz | 1.6-1.9 kHz |
| frequency sweep (p10-p90) | 3.4 kHz | 0.92 kHz | 0.98 kHz | 0.74-0.92 kHz |
| duration | 1.70 s | 0.79 s | 0.68 s | 0.7-1.3 s |
| harmonic peaks (2-6×) | 0 | 1 | 1 | 1-2 |

  The humpback calls the classifier accepts as SRKW are the higher-pitched ones (dominant about 1.1 kHz,
  centroid about 1.9 kHz). The spectrograms show tonal, harmonic sweeps around 1-2.5 kHz. That is the
  overlap with SRKW pulsed and tonal calls.
* **Embedding similarity.** The nearest SRKW-reference window of accepted humpback confusions is labelled
  `srkw_call` in most cases (64 % for the train and val humpback `known_positive` windows in Phase 7).
* **AST.** IG on AST is positive for 9 of 10 test humpback confusions, and AST also scores 1 of 4 test
  background windows positive (fig9).
* **Plausible failure mechanisms** (hypotheses, not causal proof):
  1. tonal energy in 1-4.5 kHz that the classifier, trained only on Pod.Cast SRKW calls and SRKW-free Pod.Cast
     background, has never seen as a negative;
  2. weak call localisation (positive evidence outside the call), which points to recording context or
     chain cues;
  3. acceptance by the open-set rule when the unfamiliarity score falls just under 0.640.

## E. Anomaly explanations (Phase 7 kNN)

* `outputs/phase8/explanations/anomaly_examples.json` holds, per example (the median-scoring and the top
  flagged window for each source and split): score, threshold, the 20 neighbours (distance, recording,
  source, label status, chain, site, day, RMS, QC, time) and the likely driver.
* Driver rules: chain absent from the baseline, site absent, level differs from neighbours by ≥ 6 dB, else
  "acoustic content differs".
* Results:
  * **MBARI**: recording-condition difference (0 % same-chain neighbours, -8 to -12 dB).
  * **Test humpback**: level difference (-10 to -13 dB) plus content.
  * **Pod.Cast and val humpback, median cases**: content.
  * **Vessels**: content or level.
  * **Sperm recordings** (exploratory): content. Under half of their neighbours share their chain.
* Neighbour concentration: the median share of the 20 neighbours coming from a single recording is 0.35-0.75
  depending on source and split. Recording identity is visible but not total at k = 20.
* fig4 shows the query spectrogram next to its 3 nearest reference spectrograms with metadata. Every figure
  states that a high distance is not evidence of a new species.

## F. Open-set explanations

`openset_window_explanations.csv.gz` holds 8,534 val and test windows. For each window it records:
* the state, and which rule fired, in Phase 5 order
* the unfamiliarity and confidence margins
* max-probability uncertainty and energy (context only)
* the nearest SRKW-reference window (id, recording, label, day)

The recomputed state matches Phase 6 for **every** window (0 mismatches on val and test). On test, unfamiliar
windows' nearest reference is an SRKW-negative window in 69 % of cases (1,394 of 2,029). No threshold was
changed.

## G. Event explanations

`event_explanations.csv` gives, per event: first and last window, first and last positive window, low-confidence
edge extensions, raw and refined boundaries, what stopped the start and the end, the matched IoU and a
diagnosis. `missed_bout_explanations.csv` gives the cause for every unmatched bout. All Phase 6 events are
reproduced.

| | Val | Test |
|---|---|---|
| correct | 29 | 20 |
| boundary error / fragment / merged | 3 / 3 / 2 | 7 / 4 / 2 |
| false positive (annotated recording) | 0 | 8 |
| non-target recording (humpback, vessel) | 0 | 18 |
| starts stopped by an unfamiliar window | 8 of 37 | 34 of 59 |
| missed bouts: short run (< 3 positives) | 10 | 14 |
| missed: classifier below threshold | 11 | 3 |
| missed: covered but IoU < 0.3 | 8 | 8 |
| missed: low-confidence only / rejected unfamiliar / split by unfamiliar | 5 / 3 / 0 | 3 / 3 / 2 |

fig6 shows timelines for one example of each diagnosis: p(SRKW), unfamiliarity, anomaly score, state strip,
calls, bouts, and raw and refined events with the stopping reasons.

## H. Visualisations (`outputs/phase8/figures/`, all inspected)

| Figure | Content |
|---|---|
| fig1 | correct SRKW detection |
| fig2, 2b, 2c | humpback call, humpback gap and vessel windows predicted SRKW |
| fig2d | missed SRKW |
| fig2e | humpback call correctly negative |
| fig3 | SRKW vs humpback: band occlusion profiles, CAM frequency shares, call acoustics |
| fig4 ×3 | anomaly with nearest-reference spectrograms (test humpback, test Pod.Cast, MBARI) |
| fig5 | open-set explanation scatter and margins |
| fig6 | event timelines |
| fig7 | occlusion gallery |
| fig7b | fill comparison |
| fig8 | deletion, insertion, stability, randomisation, AST IG deletion |
| fig9 | AST IG maps with two baselines |

Each window figure shows the spectrogram, CAM, occlusion and top-cell overlay on Perch's own mel axis, with
p(SRKW), unfamiliarity, anomaly score, state and p after deletion.

## I. Runtime and storage

* Perch attribution: 47 min CPU for 74 windows (about 27 s each).
* AST IG: 18 min on the RTX 4050, batch 4. Batch 16 overflowed the 6 GB GPU into shared memory and was
  stopped.
* All other stages: under 15 s each.
* Storage: `outputs/phase8` 27 MB, reports 40 KB. `data/` is 2.2 GB. No downloads and no deletions.

## J. Tests

`tests/test_phase8.py` has 16 tests covering:
* grid and time/frequency alignment
* STFT round-trip and the three masking fills
* stationary-tone behaviour of the noise-floor fill
* invalid, empty and NaN audio and maps
* the toy occlusion locating the true region
* deletion and insertion beating random
* randomisation and stability measures
* reproducible orders
* exact Perch-CAM completeness and equivalence with the Phase 4B model
* open-set rule order
* kNN neighbours equal the anomaly score, plus the driver rules (no species wording)
* event diagnoses (merged, short run, below threshold, rejected unfamiliar, fragment from an unfamiliar split,
  non-target, empty)
* call descriptors on a harmonic tone
* IG completeness and determinism on a differentiable stand-in
* storage

Full suite: **318 passed, 2 skipped** (TF-only Perch test in the torch env; symlinks on Windows).

## K. Limitations

* The deployed Perch model cannot be differentiated, so gradient attributions exist only for AST. AST is not
  the deployed classifier.
* Perch-CAM is exact for the linear head but its frequency localisation is unreliable (wide receptive fields,
  low agreement with occlusion).
* Occlusion is coarse (0.31 s × 8 mel bands) and depends on the fill. Noise-floor fill cannot remove
  stationary tones. Heavy deletion produces unnatural inputs.
* Faithfulness is measured on 48 positive windows, stability on 8. The intervals are not small.
* Acoustic descriptors are simple and some groups are tiny (val humpback n = 1-12, test humpback predicted
  negative n = 5).
* Anomaly drivers come from a documented heuristic, not a causal analysis.
* No explanation establishes biological causality. Humpback confusion mechanisms are hypotheses.
* The two runs were split by session restarts. The first 12 Perch examples used 3 random orders and 12-window
  stability budgets; the rest used 2 and 8 (recorded in `configs/xai.yaml`).

## L. Phase 9 readiness

All artefacts a dashboard needs are files keyed by window or event id:
* per-window open-set rule traces
* anomaly neighbour lists with metadata
* per-event boundary and error diagnoses
* Perch-CAM and occlusion maps (npz) for selected windows
* figures

Occlusion is too slow for every window (about 27 s), so a dashboard should compute it on demand for windows a
user opens. CAM, open-set traces and kNN neighbours are cheap enough to precompute for everything.

Recommended next modelling steps, outside the dashboard: humpback calls from more days as hard negatives for
the SRKW head, and recalibrating the unfamiliarity threshold, since accepted confusions sit just under it.
