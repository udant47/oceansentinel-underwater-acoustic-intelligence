# Phase 5 open-set evaluation protocol and unknown-data eligibility (pre-registered 2026-12-01)

Machine-readable copy: `configs/openset.yaml`. Written before any Phase 5 score was computed.

## Definitions (kept separate in code and reports)
* **Known-class recognition**: the Phase 4B SRKW detector's task: SRKW call vs Pod.Cast background, on
  Pod.Cast-chain audio.
* **Low confidence**: a known-distribution sample whose calibrated SRKW probability is close to 0.5.
* **Unknown / unfamiliar**: a sample unlike the training distribution of the detector, scored by embedding
  distance (Mahalanobis, kNN) to the training windows. It does **not** mean "a new species" and it will not catch
  every novel sound.
* **Anomaly detection** (Phase 6+): deviation from an established long-term baseline. Not addressed here.

## Unknown-data eligibility
| Data | Status in Phase 5 | Reason |
|---|---|---|
| Pod.Cast train windows (SRKW positive / negative, lp1.0) | reference ("known") distribution | the detector's training data |
| Pod.Cast val / test eligible windows | known evaluation samples | same task, new sessions |
| Humpback **confirmed call** windows (Raven-annotated) | **unknown-class evaluation** | verified class never seen by the SRKW detector; one recording day per split |
| Humpback windows re-embedded through the Pod.Cast 20 kHz chain | unknown-class evaluation (chain-controlled) | removes the >10 kHz bandwidth cue of the 44.1 kHz recordings |
| Humpback unannotated windows | excluded | content unverified |
| Vessel passage windows | exploratory (weak) | recording-level label; window content unverified |
| Sperm-whale recordings | exploratory only | presence unverified; any model-based indication is reported as such, not as verification |
| MBARI excerpts | exploratory only | unlabelled, different site and 16 kHz chain |
| Pod.Cast partial / uncertain windows | excluded from known evaluation | ambiguous labels (lp1.0) |

The humpback benchmark has **one independent group per split** and differs from Pod.Cast in recording chain,
year and season, so results show detection of *this* shift, not general unknown-class recognition.

## Procedure
1. All distributions (scaler, PCA, class means, covariance, kNN reference, temperature) are fitted on **train**
   Pod.Cast windows only.
2. Method and hyperparameters (small fixed grid) are chosen on **val** by AUROC (known val vs humpback val calls),
   ties to the simpler method.
3. The **unfamiliarity threshold** is set on known val windows only: the 95th percentile of known val scores
   (target known-acceptance 95 %), so it does not depend on the single unknown val group.
4. The **low-confidence band** is set on train out-of-fold calibrated probabilities: the narrowest symmetric band
   around 0.5 that contains at least 50 % of the train OOF errors.
5. The **test split** is opened once, after 2-4 are frozen, with an explicit flag in a separate stage.
6. Metrics: AUROC, AUPR (unknown positive), FPR at 95 % TPR, unknown recall and known acceptance at the frozen
   threshold, plus known-class metrics of accepted samples. Group-bootstrap intervals only over known groups
   (unknown has one group per split).
7. Confound diagnostics: score vs recording, day, loudness, and the chain-matched humpback comparison.
