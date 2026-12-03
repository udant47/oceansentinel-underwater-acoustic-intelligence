"""Window states -> SRKW events and separate unfamiliar segments (per recording, never across recordings).

Windows overlap (5 s windows, 1 s hop), so event times come from actual window timestamps, never from summed
durations. Rules (all configurable):

* An event starts only at a ``known_positive`` window.
* Consecutive positives form a run. Two runs are merged across a gap only if the gap consists of at most
  ``max_lowconf_bridge`` low-confidence windows, or at most ``max_negative_gap`` negative windows (mixed gaps
  need both limits), and contains no ``potentially_unfamiliar`` window (unfamiliar windows always break events).
* With ``extend_with_lowconf_edges``, low-confidence windows directly before/after an event extend it.
* Runs with fewer than ``min_positive_windows`` positives are dropped.
* Raw boundaries = [first window start, last window end]. Refined boundaries shrink both ends by
  ``boundary_shrink_s`` (2 s = window-centre frames), then events shorter than ``min_duration_s`` are dropped.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np

POS, NEG, LOW, UNF = "known_positive", "known_negative", "low_confidence", "potentially_unfamiliar"


@dataclass(frozen=True)
class SegParams:
    min_positive_windows: int = 1
    max_lowconf_bridge: int = 0
    max_negative_gap: int = 0
    boundary_shrink_s: float = 0.0
    min_duration_s: float = 0.0
    extend_with_lowconf_edges: bool = True
    window_s: float = 5.0

    def key(self) -> str:
        return (f"pos{self.min_positive_windows}_low{self.max_lowconf_bridge}_neg{self.max_negative_gap}"
                f"_shr{self.boundary_shrink_s:g}_dur{self.min_duration_s:g}")


@dataclass
class Event:
    recording_id: str
    start_s: float
    end_s: float
    raw_start_s: float
    raw_end_s: float
    window_idx: list[int] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_row(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("window_idx")
        d.update(d.pop("stats"))
        d["duration_s"] = self.duration_s
        return d


def _check_order(starts: np.ndarray) -> None:
    if len(starts) and np.any(np.diff(starts) <= 0):
        raise ValueError("window start times must be strictly increasing within a recording (sort, de-duplicate)")


def segment_recording(recording_id: str, starts: np.ndarray, states: np.ndarray, p: np.ndarray,
                      unf: np.ndarray, prm: SegParams) -> list[Event]:
    """Events for one recording. Inputs are per-window arrays sorted by start time."""
    starts, states = np.asarray(starts, float), np.asarray(states, object)
    _check_order(starts)
    n = len(starts)
    runs: list[list[int]] = []
    i = 0
    while i < n:
        if states[i] == POS:
            j = i
            while j + 1 < n and states[j + 1] == POS:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    # merge runs across short low-confidence / negative gaps (never across unfamiliar windows)
    merged: list[list[int]] = []
    bridges: list[int] = []
    for r in runs:
        if merged:
            gap = states[merged[-1][1] + 1: r[0]]
            n_low, n_neg, n_unf = int(np.sum(gap == LOW)), int(np.sum(gap == NEG)), int(np.sum(gap == UNF))
            if len(gap) and n_unf == 0 and n_low <= prm.max_lowconf_bridge and n_neg <= prm.max_negative_gap:
                merged[-1][1] = r[1]
                bridges[-1] += 1
                continue
        merged.append(list(r))
        bridges.append(0)
    events: list[Event] = []
    for (a, b), nb in zip(merged, bridges):
        n_pos = int(np.sum(states[a:b + 1] == POS))
        if n_pos < prm.min_positive_windows:
            continue
        if prm.extend_with_lowconf_edges:
            while a - 1 >= 0 and states[a - 1] == LOW:
                a -= 1
            while b + 1 < n and states[b + 1] == LOW:
                b += 1
        raw_s, raw_e = float(starts[a]), float(starts[b] + prm.window_s)
        s, e = raw_s + prm.boundary_shrink_s, raw_e - prm.boundary_shrink_s
        if e <= s:                      # very short runs: keep a 1 s interval at the run centre
            c = 0.5 * (raw_s + raw_e)
            s, e = c - 0.5, c + 0.5
        idx = list(range(a, b + 1))
        st = states[a:b + 1]
        pw, uw = np.asarray(p, float)[a:b + 1], np.asarray(unf, float)[a:b + 1]
        stats = {"n_windows": len(idx), "n_positive": n_pos, "n_low_confidence": int(np.sum(st == LOW)),
                 "n_negative_bridged": int(np.sum(st == NEG)), "n_bridged_gaps": nb,
                 "frac_positive": n_pos / len(idx), "frac_low_confidence": float(np.mean(st == LOW)),
                 "p_mean": float(pw.mean()), "p_max": float(pw.max()), "p_min": float(pw.min()),
                 "unf_mean": float(uw.mean()), "unf_max": float(uw.max())}
        stats["event_confidence"] = event_confidence(stats)
        ev = Event(recording_id, s, e, raw_s, raw_e, idx, stats)
        if ev.duration_s >= prm.min_duration_s:
            events.append(ev)
    return events


def event_confidence(stats: Mapping[str, Any]) -> float:
    """Interpretable 0-1 score = median-free summary of *non-independent* windows: mean SRKW probability
    weighted by the share of positive windows. Not a calibrated probability."""
    return float(stats["p_mean"] * stats["frac_positive"])


@dataclass
class Segment:
    recording_id: str
    start_s: float
    end_s: float
    n_windows: int
    unf_mean: float
    unf_max: float
    frac_unfamiliar: float
    overlaps_event: bool = False


def unfamiliar_segments(recording_id: str, starts: np.ndarray, states: np.ndarray, unf: np.ndarray,
                        window_s: float = 5.0) -> list[Segment]:
    """Consecutive ``potentially_unfamiliar`` windows -> intervals (never labelled SRKW or a species)."""
    starts, states, unf = np.asarray(starts, float), np.asarray(states, object), np.asarray(unf, float)
    _check_order(starts)
    out, i, n = [], 0, len(starts)
    while i < n:
        if states[i] == UNF:
            j = i
            while j + 1 < n and states[j + 1] == UNF:
                j += 1
            out.append(Segment(recording_id, float(starts[i]), float(starts[j] + window_s), j - i + 1,
                               float(unf[i:j + 1].mean()), float(unf[i:j + 1].max()), 1.0))
            i = j + 1
        else:
            i += 1
    return out


def flag_overlaps(events: Iterable[Event], segments: list[Segment]) -> None:
    for ev in events:
        hits = [s for s in segments if s.recording_id == ev.recording_id and min(ev.raw_end_s, s.end_s) - max(ev.raw_start_s, s.start_s) > 0]
        ev.stats["overlaps_unfamiliar"] = bool(hits)
        for s in hits:
            s.overlaps_event = True
