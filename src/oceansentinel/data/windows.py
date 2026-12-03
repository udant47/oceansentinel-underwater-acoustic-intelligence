"""Metadata-only window index for future preprocessing (no audio is cut in Phase 1).

Windows are generated per recording, so each inherits exactly one ``split`` and ``group_id``.
Timestamps are seconds from the start of the file (the same unit as annotations). Labels on a
window are the mapped labels of events overlapping it by at least ``min_overlap_s`` (or the full
event if shorter), plus recording-level labels. Windows touching an excluded or uncertain annotation are
marked ``uncertain`` so later phases never treat them as clean negatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from oceansentinel.data.manifest import Annotation, Recording


@dataclass(frozen=True)
class WindowSpec:
    recording_id: str
    index: int
    start_s: float
    end_s: float
    split: str
    group_id: str
    labels: tuple[str, ...]
    uncertain: bool = False     # overlaps an excluded/uncertain annotation: must not be used as a negative


def window_starts(duration_s: float, window_s: float, hop_s: float) -> list[float]:
    """Start times covering the file; a final window is aligned to the end so no audio is dropped."""
    if window_s <= 0 or hop_s <= 0:
        raise ValueError("window_s and hop_s must be > 0")
    if duration_s <= 0:
        return []
    if duration_s <= window_s:
        return [0.0]
    n = int((duration_s - window_s) // hop_s) + 1
    starts = [round(i * hop_s, 6) for i in range(n)]
    if starts[-1] + window_s < duration_s - 1e-6:
        starts.append(round(duration_s - window_s, 6))
    return starts


def iter_windows(rec: Recording, anns: list[Annotation], window_s: float, hop_s: float,
                 min_overlap_s: float = 0.5) -> Iterator[WindowSpec]:
    if rec.duration_seconds is None:
        return
    usable = [a for a in anns if a.mapped_label and not a.exclusion_reason]
    doubtful = [a for a in anns if (a.exclusion_reason or a.confidence == "human_uncertain") and a.start_s is not None
                and a.end_s is not None and a.end_s > a.start_s]
    rec_level = tuple(sorted({a.mapped_label for a in usable if a.start_s is None}))  # type: ignore[misc]
    events = [a for a in usable if a.start_s is not None]
    for i, s in enumerate(window_starts(rec.duration_seconds, window_s, hop_s)):
        e = min(s + window_s, rec.duration_seconds)
        labs = set(rec_level)
        for a in events:
            ov = min(e, a.end_s) - max(s, a.start_s)  # type: ignore[operator, type-var]
            need = min(min_overlap_s, a.end_s - a.start_s)  # type: ignore[operator]
            if ov >= need - 1e-9 and ov > 0:
                labs.add(a.mapped_label)  # type: ignore[arg-type]
        unsure = any(min(e, a.end_s) - max(s, a.start_s) > 0 for a in doubtful)  # type: ignore[operator, type-var]
        yield WindowSpec(rec.recording_id, i, s, e, rec.split, rec.group_id, tuple(sorted(labs)), unsure)
