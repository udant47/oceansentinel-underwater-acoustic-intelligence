"""Anomaly events: consecutive anomalous windows -> timestamped intervals, per recording.

Reuses the Phase 6 segmentation engine (``events.segmentation.segment_recording``): anomalous windows play
the role of the "start-capable" state, everything else is a negative, so the same overlap-aware timestamp
logic, gap bridging, minimum-run and boundary rules apply. Anomaly events are kept separate from SRKW
events (never merged); overlaps are only reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from oceansentinel.events.segmentation import NEG, POS, SegParams, segment_recording


@dataclass(frozen=True)
class AnomalyEventParams:
    threshold: float
    smooth_windows: int = 1          # centred rolling median over this many windows (odd; 1 = off)
    min_windows: int = 2             # minimum anomalous windows per event
    max_gap_windows: int = 1         # non-anomalous windows that may be bridged inside an event
    boundary_shrink_s: float = 2.0   # same window-centre convention as Phase 6
    window_s: float = 5.0

    def seg_params(self) -> SegParams:
        return SegParams(min_positive_windows=self.min_windows, max_lowconf_bridge=0,
                         max_negative_gap=self.max_gap_windows, boundary_shrink_s=self.boundary_shrink_s,
                         min_duration_s=0.0, extend_with_lowconf_edges=False, window_s=self.window_s)


def smooth(scores: np.ndarray, w: int) -> np.ndarray:
    """Centred rolling median (edges use the available neighbours). Never crosses recordings because it is
    applied per recording."""
    s = np.asarray(scores, float)
    if w <= 1 or len(s) == 0:
        return s.copy()
    if w % 2 == 0:
        raise ValueError("smoothing window must be odd")
    h = w // 2
    return np.array([np.median(s[max(0, i - h): i + h + 1]) for i in range(len(s))])


@dataclass
class AnomalyEvent:
    recording_id: str
    start_s: float
    end_s: float
    raw_start_s: float
    raw_end_s: float
    n_windows: int
    n_anomalous: int
    score_mean: float
    score_max: float
    exceedance_mean: float          # mean (score - threshold) over anomalous windows; >0, not a probability
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_row(self) -> dict[str, Any]:
        d = {k: v for k, v in vars(self).items() if k != "extra"}
        d["duration_s"] = self.duration_s
        d.update(self.extra)
        return d


def anomaly_events(recording_id: str, starts: np.ndarray, scores: np.ndarray,
                   prm: AnomalyEventParams) -> list[AnomalyEvent]:
    starts, raw = np.asarray(starts, float), np.asarray(scores, float)
    if len(starts) != len(raw):
        raise ValueError("starts and scores must have the same length")
    if len(raw) == 0:
        return []
    if not np.isfinite(raw).all():
        raise ValueError(f"{recording_id}: non-finite anomaly scores")
    s = smooth(raw, prm.smooth_windows)
    flag = s >= prm.threshold
    states = np.where(flag, POS, NEG).astype(object)
    out = []
    for ev in segment_recording(recording_id, starts, states, s, raw, prm.seg_params()):
        idx = np.asarray(ev.window_idx)
        fl = flag[idx]
        out.append(AnomalyEvent(recording_id, ev.start_s, ev.end_s, ev.raw_start_s, ev.raw_end_s, len(idx),
                                int(fl.sum()), float(raw[idx].mean()), float(raw[idx].max()),
                                float((s[idx][fl] - prm.threshold).mean())))
    return out


def overlaps(a: tuple[float, float], intervals: Iterable[tuple[float, float]]) -> bool:
    return any(min(a[1], b) - max(a[0], x) > 0 for x, b in intervals)
