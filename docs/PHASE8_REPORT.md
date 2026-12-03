# Phase 8 Report: Explainable AI, Model Interpretability and Acoustic Evidence (audited)

Date: 2026-12-02. This version replaces the first Phase 8 report after an independent audit (section 13); the
pre-audit text is kept in `outputs/reports/phase8/PHASE8_REPORT_pre_audit.md`. Phase 9 not started.

Labels used throughout: **[V]** verified by recomputation or a test, **[O]** observation from the outputs,
**[H]** hypothesis, **[L]** limitation.

## 1. Final implementation summary

* **Classification, Perch (deployed).**
  * Primary method: STFT occlusion through the complete pipeline (waveform → perch-hoplite normalisation →
    Perch → linear head → temperature), **local-mean fill**. The fill was changed from noise floor after the
    audit.
  * Secondary: Perch-CAM, an exact decomposition of the logit over Perch's own 16 × 4 spatial grid.
* **Classification, AST (challenger).** Integrated Gradients through fbank → AST → pooler → head.
* **Anomaly.** Example-based explanation from the real Phase 7 kNN: neighbours, distances, metadata and a
  rule-based likely driver.
* **Open set.** A per-window trace of the Phase 5 rules.
* **Events.** Per-event boundary trace and error diagnosis from the Phase 6 frozen segmentation.

**Faithfulness** (local-mean deletion of the top 12.5 % of cells, 48 positive windows from 18 recordings):
* median p(SRKW) falls from 0.99 to 0.019, against 0.97 for the same number of random cells;
* mean paired drop vs random 0.74, recording-clustered 95 % CI 0.64-0.80 **[V]**;
* Perch-CAM order: drop 0.37 (CI 0.17-0.49) **[V]**.

**Main audit finding.** Masking can itself *create* SRKW evidence. With the originally pre-registered
noise-floor fill, masking a random 12.5 % of cells raised the median p of background windows from 0.02 to
0.48. All results that depended on that fill were corrected or reclassified (section 13).

## 2. Actual model architectures inspected

| Component | File | Structure (verified) | Differentiable |
|---|---|---|---|
| Perch 2.0 | `checkpoints/perch/perch_v2_cpu` SavedModel | in (N, 160000) at 32 kHz after perch-hoplite normalisation; out `embedding` (N, 1536) = **exact mean** of `spatial_embedding` (N, 16, 4, 1536) (max diff 9e-8), `spectrogram` (N, 500, 128), `label` (N, 14795) | **no**: "The jax2tf-converted function does not support gradients" |
| Perch front end | inside the SavedModel | 128 mel bins, HTK mel 60-16,000 Hz (8 of 8 tones in the expected band), 10 ms frames | - |
| SRKW head (deployed) | `outputs/models/phase4b/perch_srkw_selected.joblib` | StandardScaler + L2 logistic regression; T = 1.6015 from `outputs/models/phase5/openset_policy.joblib` | linear |
| Open set | Phase 5 policy | kNN-1 cosine to 1,478 train Pod.Cast windows ≥ 0.640 → unfamiliar; else \|p - 0.5\| ≤ 0.2225 → low confidence; else p ≥ 0.5 | - |
| Events | Phase 6 frozen config (sha a5438ccc...) | runs of ≥ 3 `known_positive` windows, no gap bridging, low-confidence edge extension, 2 s shrink; **no smoothing, no minimum duration** | - |
| Anomaly | Phase 7 frozen config (sha 846e5a23...) | kNN k = 20, Euclidean, standardised Perch, 2,186 `extended_background` train windows, threshold 53.16 | - |
| AST | `checkpoints/ast` + `ast_srkw_selected.joblib` | Kaldi fbank (1024 × 128, 16 kHz, 10.24 s) → 12-layer ViT (`model.layers`) → pooler (768) → logistic regression; torch head = sklearn head (max logit diff 1.9e-6) | yes |

## 3. Explanation methods implemented

| Method | Explains | Code |
|---|---|---|
| STFT occlusion, 16 time × 8 mel-band cells (0.3125 s × about 1/8 of the mel axis), local-mean fill | complete Perch pipeline | `xai/regions.py`, `scripts/phase8_perch.py`, `scripts/phase8_perch_localmean.py` |
| Perch-CAM φ_c = (1/64)·w·((s_c − μ)/σ), Σφ + b = logit | head on Perch's spatial features (exact) | `xai/perch.py` |
| Integrated Gradients (64 midpoint steps; baselines: normalised-fbank zero, which is the AudioSet *mean* level and not silence, and per-bin noise floor) | AST fbank → logit | `xai/ast_ig.py` |
| Deletion / insertion / head randomisation / stability / recording-clustered bootstrap | faithfulness | `xai/faithfulness.py`, `phase8_run.py --stage audit` |
| kNN neighbours + driver rule | Phase 7 anomaly | `xai/explain.py` |
| Rule trace | Phase 5 states | `xai/explain.py` |
| Boundary trace + diagnosis | Phase 6 events | `xai/explain.py` |
| Call descriptors | annotated calls (signal processing) | `xai/acoustics.py` |

## 4. Methods that were unsuitable

* **IG and Grad-CAM on Perch:** no gradients in the deployed SavedModel **[V]**.
* **Grad-CAM on AST:** a transformer with no convolutional feature maps beyond the patch projection.
* **Grad-CAM on PANNs:** possible, but PANNs makes no OceanSentinel decision.
* **Max-softmax / energy as open-set explanations:** monotone in the logit for this binary head (Phase 5).
  Reported for context only.
* **Mahalanobis:** not part of the deployed Phase 5 policy, so it is not explained.
* **Zero and noise-floor fills:** create strong artefacts (section 13).
* **Insertion test:** passes through heavily masked, artefact-prone inputs, so it is not used as evidence.

## 5. Classification explanation results

**Sanity [V].**
* p reproduced against Phase 6 for 74 windows: max |Δp| 0.021, from fp16 embedding storage.
* CAM completeness ≤ 6e-7. STFT round-trip |Δlogit| ≤ 1e-4.
* Tones land in their mel band (8 of 8); 0.2 s bursts land in their time cell ± 1 (4 of 4).
* No NaN or inf (checked per stored array). Labels are never inputs to any map.

**Figure-2 example, recomputed independently from raw audio** (`outputs/reports/phase8/audit_perch_example.json`)
**[V]**:
* Humpback test recording `211026-133018-OS-humpback-47min-clip` at 1085 s: p = 0.7996 (Phase 6: 0.7997;
  through the Phase 4B Model object: 0.79956); unfamiliarity 0.608; anomaly 57.56; `known_positive`.
* Recomputed CAM and noise-floor occlusion match the stored maps (max diff 1e-7 and 1.6e-7); the top 16 cells
  are identical.
* Deleting them (noise floor) gives p = 0.0171, as reported.
* 50 fresh random 16-cell deletions: mean 0.857, median 0.931, range 0.39-0.9997, 4 % below 0.5. Most random
  deletions *raise* p above 0.80, because 78 of 128 cells carry counter-evidence (and the artefact in
  section 13).
* Masked audio: inside the mask 0.89 × the floor; elsewhere unchanged (median 2e-6 dB).
* With the corrected local-mean fill, deleting that window's top 16 local-mean cells gives p = 0.001.
* One example does not establish general faithfulness. That is measured below.

**Deletion faithfulness, corrected** (local-mean fill, 48 windows with p ≥ 0.5, 18 recordings, 7 groups; 3
random orders per window; CI = recording-clustered bootstrap) **[V]**:

| Order of deleted cells | p after 12.5 % (median) | Paired drop vs random (mean, 95 % CI) | Windows below random | p after 25 % | Drop at 25 % |
|---|---|---|---|---|---|
| local-mean occlusion | 0.019 | 0.74 (0.64-0.80) | 100 % | 0.045 | 0.60 (0.48-0.67) |
| noise-floor occlusion (cross-fill check) | 0.126 | 0.63 (0.52-0.68) | 100 % | 0.089 | 0.56 (0.43-0.64) |
| Perch-CAM | 0.49 | 0.37 (0.17-0.49) | 79 % | 0.54 | 0.31 (0.03-0.49) |
| random | 0.97 | | | 0.91 | |

* Occlusion ranks evidence far better than chance even when the map and the deletion use different fills.
  Deleting by the map's own fill slightly favours occlusion (a circularity caveat).
* CAM is clearly weaker. It also agrees with occlusion at chance level (rank correlation ≈ 0). Because of
  Perch's wide receptive fields, CAM's frequency cells are not a reliable localisation **[O]**.
* AST IG (29 positive windows, 15 recordings): deletion gain vs random 0.21 (CI 0.03-0.33).
* AST IG completeness: median relative error 0.018 % (noise-floor baseline), 0.12 % (zero baseline) **[V]**.

**Randomisation [V].**
* Permuting the Perch head weights changes the occlusion maps almost completely (median Spearman 0.08) and CAM
  only partly (0.33).
* AST cascading randomisation: 0.37 with the last 4 layers randomised, 0.02 with all 12.
* Perch's own weights cannot be randomised: they are not accessible in the SavedModel **[L]**.

**Stability (8 windows from 7 recordings) [V].**
* Under 30 dB white noise: Spearman 0.99 (CAM) and 0.92 (noise-floor occlusion).
* +6 dB gain: 1.00. This is **trivially** expected, because Perch peak-normalises every window; it says
  nothing about explanation robustness **[O]**.

**Positive and negative values.** Map values are logit drops. Positive means the cell supports SRKW; negative
means removing the cell raises p, i.e. counter-evidence, or (under noise-floor fill) partly an artefact.
Overlays now mark exactly the cells used in the reported deletion step.

## 6. Humpback vs SRKW analysis

**Scale [V].**
* Test humpback call windows with p ≥ 0.5: 729 are `potentially_unfamiliar` and 68 are `known_positive`
  overlapping a call by ≥ 0.5 s. 20 more `known_positive` windows sit on unannotated gaps.
* 82 of the 104 humpback `known_positive` windows lie within 0.05 below the unfamiliarity threshold (fig5).

**Attribution by band** (test; median, over windows, of the summed single-cell local-mean logit drops; n per
category: SRKW true positive 8, humpback call predicted SRKW 10, humpback call predicted negative 6, humpback
call unfamiliar 4, background 4) **[V]**:

| Band (kHz) | 0-0.4 | 0.4-0.9 | 0.9-1.7 | 1.7-2.9 | 2.9-4.5 | 4.5-7.0 | 7.0-10.6 | 10.6-16 |
|---|---|---|---|---|---|---|---|---|
| SRKW true positive | 0.5 | -0.9 | -3.8 | 0.0 | **10.4** | 0.7 | 3.5 | 0.3 |
| humpback call predicted SRKW | -1.7 | -0.8 | -2.7 | 1.7 | **4.5** | 1.9 | 3.0 | -2.3 |
| humpback call predicted negative | 0.1 | -2.2 | -3.9 | -1.3 | 3.3 | 7.0 | 2.5 | -3.7 |
| background | -0.3 | -1.5 | -3.4 | -0.7 | 1.8 | -0.3 | 2.4 | 0.6 |

**Shared vs different.**
* Shared **[O]**: in every category the 2.9-4.5 kHz band carries positive SRKW evidence and 0.9-1.7 kHz counter-
  evidence. The classifier relies on the same band for SRKW calls and humpback false alarms, with a weaker
  contribution for the latter.
* Different **[O]**:
  * For SRKW calls, 82 % of positive evidence lies inside the annotated call (chance 75 %, i.e. little
    excess).
  * For humpback false alarms, 47 % (chance 41 %), so evidence is barely concentrated on the call.
  * In the figure-2 example the humpback fundamental (around 250 Hz) counts *against* SRKW, while a harmonic
    near 1-1.7 kHz and 3-4.5 kHz cells count for it.

**Call acoustics** (human-verified, non-excluded annotations only, uncertain "?" excluded; calls fully inside one
5 s window; descriptive):

| Group (test) | n | dominant Hz | centroid Hz | sweep p10-p90 Hz | duration s |
|---|---|---|---|---|---|
| SRKW calls predicted positive | 117 | 1,438 | 2,968 | 3,406 | 1.70 |
| humpback calls predicted SRKW (accepted) | 30 | 1,141 | 1,929 | 916 | 0.79 |
| humpback calls p ≥ 0.5 but unfamiliar | 120 | 688 | 1,752 | 981 | 0.68 |
| humpback calls predicted negative | 5 (+40 unfamiliar) | 719-859 | 1,601-1,891 | 741-925 | 0.70-1.35 |

* Groups with n < 10 (six groups, e.g. val humpback n = 1-2) are shown with n and not interpreted.
* Accepted humpback confusions are the higher-pitched humpback calls (dominant about 1.1 kHz, centroid
  about 1.9 kHz), closer to SRKW calls. They remain shorter with much less frequency sweep **[O]**.
* Call-band SNR (300-8000 Hz) is low for every group (median 0-3 dB), so the descriptors are noisy **[L]**.

**Plausible failure mechanisms [H]** (attribution does not establish biological causality):
1. Tonal energy reaching 2.9-4.5 kHz, the band the head weights most, in a class (humpback) it never saw as a
   negative.
2. Weak call localisation of the evidence, suggesting a contribution from recording context or chain.
3. Borderline open-set acceptance: unfamiliarity just under 0.640.

## 7. Anomaly explanation results

* The Phase 7 detector is refitted from the frozen config on the same training rows. It reproduces the saved
  Phase 7 scores to 1.5e-5 on all four splits **[V]**.
* The 20-th neighbour distance equals the score (unit test). Neighbour indices refer to the same reference
  order as the fit, so metadata (recording, source, label status, chain, site, day, RMS, QC, time) is correct
  **[V]**.
* 26 explained examples: the median-scoring and the top flagged window per source and split.
* Neighbour concentration (median share of the 20 neighbours from one recording): 0.35-0.75 by source and
  split. The same-recording effect is visible but not total at k = 20 **[O]**.
* Likely drivers, from the documented rule **[O]**:

| Source | Driver |
|---|---|
| MBARI | recording-condition difference (16 kHz chain absent from the baseline; 0 % same-chain neighbours; -8 to -12 dB) |
| test humpback | level difference (-10 to -13 dB vs neighbours) plus content |
| Pod.Cast, val humpback (median cases) | content |
| vessels | content or level |
| sperm (exploratory) | content; under 50 % same-chain neighbours |

* fig4 (test humpback) shows that the nearest "background" neighbours, from the 2021-10-28 humpback gaps,
  contain visible tonal calls. This confirms the Phase 7 caveat that the gaps are not call-free **[O]**.
* No explanation names a species. High distance is reported as distance, not novelty.

## 8. Open-set explanation results

* `openset_window_explanations.csv.gz` (8,534 val + test windows). The recomputed state equals the Phase 6/5
  state for **every** window (0 mismatches) **[V]**.
* Each record gives the fired rule, both margins, the max-probability uncertainty and the energy (context
  only), and the nearest SRKW-reference window with its label.
* On test, the nearest reference of unfamiliar windows is an SRKW-negative window for 1,394 of 2,029 **[O]**.
* No threshold was changed.

## 9. Event explanation results

* All Phase 6 events are reproduced (37 val, 59 test) **[V]**. The per-event false-positive breakdown sums
  exactly to Phase 6's FP counts (8 val, 21 test) **[V]**. Timestamps are window starts in recording time;
  window centres are plotted at start + 2.5 s.
* Phase 6 has no smoothing and no minimum-duration filter. Its "hysteresis" is that low-confidence windows
  can extend but never start an event.

| | Val | Test |
|---|---|---|
| correct | 29 | 20 |
| boundary error / fragment / merged bouts | 3 / 3 / 2 | 7 / 4 / 2 |
| false positive (annotated recording) | 0 | 8 |
| non-target recording (humpback, vessel) | 0 | 18 |
| event starts stopped by an unfamiliar window | 8 of 37 | 34 of 59 |
| missed bouts: run < 3 positives / below threshold / covered but IoU < 0.3 | 10 / 11 / 8 | 14 / 3 / 8 |
| missed: low-confidence only / rejected unfamiliar / split by unfamiliar | 5 / 3 / 0 | 3 / 3 / 2 |

Boundary errors follow from window behaviour **[O]**:
* 5 s windows with a 2 s shrink;
* unfamiliar windows inside bouts, which split events;
* short positive runs dropped by the 3-window minimum.

## 10. Deletion and insertion measurements

See section 5 for corrected deletion. Insertion (noise floor; occlusion 0.92 vs random 0.87; CAM 0.78)
starts from a fully masked window and passes through artefact states (section 13). It is **not used as
evidence of faithfulness**. Recording-clustered paired gains: occlusion +0.06 (CI 0.00-0.09), CAM -0.13
(CI -0.21 to -0.08).

## 11. Stability and randomisation measurements

See section 5. Only 8 windows from 7 recordings were tested for stability, and the gain perturbation is
uninformative for Perch **[L]**.

## 12. Statistical limitations

* The faithfulness sample is 48 positive windows but only 18 recordings (7 groups). The largest single recording
  (the test humpback recording) contributes 37.5 %, and 6 pairs of example windows overlap in time. All CIs
  therefore resample recordings.
* Categories are small (4-10 windows). Category medians are descriptive.
* Examples were drawn at random within predefined categories (seed 0) before any attribution. No example was
  replaced.

## 13. Bugs and problems found by the audit, and corrections

| # | File | Problem | Affects | Correction |
|---|---|---|---|---|
| 1 | `configs/xai.yaml`, `scripts/phase8_perch.py` (noise-floor fill) | Masking creates SRKW evidence. Background windows: median p 0.02 → 0.48 after random 12.5 % masking, 6/8 cross 0.5 for some masking ≤ 25 %. Humpback negatives 0.73; SRKW misses 0.46. Zero fill is worse (val: 0.64). | **validity**: deletion magnitudes, insertion, negative map values, 1-D band profile | Re-measured with local-mean fill for all 74 windows (`scripts/phase8_perch_localmean.py`, `attributions_localmean/`). Local mean: background 0.04 at 12.5 %, 0.16 at 25 %, but 3/8 still cross 0.5 in some random draw, so the artefact is reduced, not absent. Faithfulness restricted to ≤ 25 % deletion; band profiles recomputed from local-mean cells; insertion reclassified. Original noise-floor results kept, labelled. |
| 2 | `phase8_run.py` summary | No confidence intervals; windows treated as independent | statistics | Recording-clustered bootstrap (`xai/faithfulness.cluster_bootstrap`), unique-recording counts, overlap count |
| 3 | report | Random-order control described as a neutral reference; it raises p in 65 % of positive windows | interpretation | Documented: a paired equal-size control, not a no-effect baseline |
| 4 | `phase8_run.py` fig2 | Overlay showed top 10 % cells while the caption reported deleting 12.5 % | presentation | Overlay = exactly the deleted 16 cells |
| 5 | `phase8_run.py` fig6 | Unfamiliarity (0.64) and anomaly (53.164) thresholds hard-coded | presentation / maintainability | Read from the Phase 5 policy and the Phase 7 frozen config |
| 6 | `phase8_run.py` fig4 | Spectrograms used channel 0, but the model input uses each recording's Phase 2 rule (humpback: mean of 2, vessels: energy select) | presentation | `preprocess.channels.apply` with Phase 2 channel stats |
| 7 | `xai/acoustics.py` harmonic_peaks | Scored 0 for 81 % of SRKW calls, which are harmonic/pulsed. The measure counts multiples of the dominant peak, not of f0 | validity of one descriptor | Removed from figures and conclusions; documented as unvalidated |
| 8 | fig3 | Group sizes not shown | presentation | n on every box |
| 9 | report | Gain stability presented as evidence | interpretation | Marked as trivially invariant |
| 10 | report | AST "zero" baseline described as silence | documentation | Zero in normalised fbank = AudioSet mean level |
| 11 | report | "Band occlusion" profile came from 1-D noise-floor band masking (artefact-prone) | validity | Replaced by local-mean cell sums; conclusion changed from "spread over many bands" to "shared 2.9-4.5 kHz reliance, weaker for humpback" |

Not changed: models, checkpoints, embeddings, labels, splits, and all Phase 5-7 thresholds and parameters. No
retraining.

## 14. Automated test results

* `tests/test_phase8.py`: 18 tests. 16 original, plus recording-clustered bootstrap and local-mean level
  preservation.
* Full suite in `.venv`: **320 passed, 2 skipped** (TF-only Perch test; symlinks not permitted on Windows).
* `tests/test_phase8.py` in `.venv-tf`: 17 passed, 1 skipped (no torch).

## 15. Runtime and storage

| Run | Time | Notes |
|---|---|---|
| Perch attribution | 47 min CPU | 74 windows, peak RSS 2.8 GB |
| Local-mean re-measurement | about 16 min | about 16 s per test window |
| AST IG | 18 min | RTX 4050, batch 4; batch 16 spilled into shared GPU memory |
| Independent example audit | about 1 min | |

* Storage: `outputs/phase8` 27 MB (including `attributions_localmean`), reports 52 KB. No downloads and no
  deletions; `data/` 2.2 GB.
* Long jobs run as detached processes because two session restarts killed child processes.

## 16. Remaining limitations

* Perch cannot be differentiated and its weights cannot be randomised. Gradient methods exist only for the
  non-deployed AST.
* Masking artefacts are reduced, not removed. The SRKW head responds to edited spectra (itself a robustness
  weakness of the classifier). Deletion beyond 25 % and insertion are not interpretable.
* Coarse cells (0.31 s × 1/8 mel axis). Perch-CAM frequency localisation is unreliable.
* Small, clustered samples. Acoustic descriptors are simple, with low call-band SNR. Anomaly drivers are
  heuristic.
* Attribution shows what the model uses, not why the animals sound alike. All mechanisms in section 6 are
  hypotheses.

## 17. Phase 9 readiness

**Ready:**
* window and event ids link classifier state, open-set trace, anomaly neighbours and event diagnosis;
* CSV/JSON/npz outputs and figures exist for every component.

**Caveats a dashboard must show:**
* occlusion maps are coarse and approximate (local-mean fill, top cells only);
* CAM is not a localisation;
* anomaly drivers are rule-based.

**Compute:** occlusion takes about 16-27 s per window on CPU, so it must be on demand. CAM, open-set traces,
event traces and kNN neighbours are cheap enough to precompute.

**Verdict:** Phase 8 meets the acceptance criteria with the corrections above. The report matches the code; the
key numbers were reproduced from raw audio; all explanations use the real Phase 5-7 outputs; tests pass;
storage is within budget; and the main validity problem (masking artefacts) is documented and mitigated rather
than hidden.
