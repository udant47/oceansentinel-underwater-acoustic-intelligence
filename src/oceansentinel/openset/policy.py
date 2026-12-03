"""Four-state confidence / rejection policy for the SRKW detector.

States (assigned in this order):
1. ``potentially_unfamiliar``: unknown score >= unfamiliarity threshold (set on known val windows so that
   ~95 % of known samples are accepted).
2. ``low_confidence``: calibrated SRKW probability inside [0.5 - w, 0.5 + w] (w set on train OOF errors).
3. ``known_positive`` / ``known_negative``: otherwise, by probability >= 0.5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

STATES = ("known_positive", "known_negative", "low_confidence", "potentially_unfamiliar")


@dataclass(frozen=True)
class RejectionPolicy:
    unfamiliar_threshold: float
    low_conf_halfwidth: float
    decision_threshold: float = 0.5

    def assign(self, p_pos: np.ndarray, unknown_score: np.ndarray) -> np.ndarray:
        p = np.asarray(p_pos, float)
        u = np.asarray(unknown_score, float)
        out = np.where(p >= self.decision_threshold, "known_positive", "known_negative").astype(object)
        out[np.abs(p - self.decision_threshold) <= self.low_conf_halfwidth] = "low_confidence"
        out[u >= self.unfamiliar_threshold] = "potentially_unfamiliar"
        return out

    def to_dict(self) -> dict:
        return asdict(self)


def unfamiliar_threshold_from_known(score_known: np.ndarray, acceptance: float = 0.95) -> float:
    """Score below which ``acceptance`` of known samples fall (uses known data only)."""
    if not 0 < acceptance < 1:
        raise ValueError("acceptance must be in (0, 1)")
    return float(np.quantile(np.asarray(score_known, float), acceptance))


def low_confidence_halfwidth(p_pos: np.ndarray, y: np.ndarray, error_coverage: float = 0.5,
                             threshold: float = 0.5) -> float:
    """Narrowest symmetric band |p - threshold| <= w containing ``error_coverage`` of the misclassified samples."""
    p, y = np.asarray(p_pos, float), np.asarray(y, int)
    err = (p >= threshold) != (y == 1)
    if not err.any():
        return 0.0
    return float(np.quantile(np.abs(p[err] - threshold), error_coverage))
