"""Annotation validation: labels, time boundaries, overlaps and conflicts.

Original values are never changed. Problems are returned as findings and, where an annotation must
not be used, recorded in ``Annotation.exclusion_reason`` with the original label/times kept.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from oceansentinel.data.manifest import Annotation, Recording

TOLERANCE_S = 0.05   # allow tiny rounding past the file end


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str     # error | warning | info
    clip_id: str
    recording_id: str
    detail: str


def validate_annotations(recs: list[Recording], anns: list[Annotation]) -> list[Finding]:
    by_id = {r.recording_id: r for r in recs}
    out: list[Finding] = []

    def flag(a: Annotation, code: str, sev: str, detail: str, exclude: bool) -> None:
        out.append(Finding(code, sev, a.clip_id, a.recording_id, detail))
        if exclude and not a.exclusion_reason:
            a.exclusion_reason = f"{code}: {detail}"

    seen_clip: Counter[str] = Counter(a.clip_id for a in anns)
    for a in anns:
        rec = by_id.get(a.recording_id)
        if rec is None:
            flag(a, "ORPHAN_ANNOTATION", "error", "recording not in manifest", True)
            continue
        if seen_clip[a.clip_id] > 1:
            flag(a, "DUPLICATE_CLIP_ID", "error", a.clip_id, True)
        if not a.original_label:
            flag(a, "MISSING_LABEL", "error", "empty original label", True)
        if (a.start_s is None) != (a.end_s is None):
            flag(a, "HALF_OPEN_INTERVAL", "error", f"start={a.start_s} end={a.end_s}", True)
            continue
        if a.start_s is None:
            continue  # recording-level label
        if a.start_s < 0:
            flag(a, "NEGATIVE_START", "error", f"start={a.start_s:.3f}", True)
        if a.end_s <= a.start_s:  # type: ignore[operator]
            flag(a, "INVALID_INTERVAL", "error", f"start={a.start_s:.3f} end={a.end_s:.3f}", True)
        if rec.duration_seconds is not None and a.end_s > rec.duration_seconds + TOLERANCE_S:  # type: ignore[operator]
            flag(a, "OUT_OF_RANGE", "error",
                 f"end={a.end_s:.3f}s > duration={rec.duration_seconds:.3f}s", True)
        if a.confidence == "human_uncertain":
            flag(a, "UNCERTAIN_LABEL", "warning", a.original_label, False)

    # overlaps within a recording
    timed: dict[str, list[Annotation]] = defaultdict(list)
    for a in anns:
        if a.start_s is not None and a.end_s is not None and a.end_s > a.start_s:
            timed[a.recording_id].append(a)
    for items in timed.values():
        items.sort(key=lambda a: (a.start_s, a.end_s))
        for i, a in enumerate(items):
            for b in items[i + 1:]:
                if b.start_s >= a.end_s:  # type: ignore[operator]
                    break
                same_mapped = a.mapped_label == b.mapped_label
                if a.start_s == b.start_s and a.end_s == b.end_s and a.original_label == b.original_label:
                    out.append(Finding("DUPLICATE_EVENT", "warning", b.clip_id, b.recording_id,
                                       f"identical to {a.clip_id}"))
                elif same_mapped:
                    out.append(Finding("OVERLAP_SAME_CLASS", "info", b.clip_id, b.recording_id,
                                       f"overlaps {a.clip_id} ({a.original_label} / {b.original_label})"))
                elif a.mapped_label is None or b.mapped_label is None:
                    out.append(Finding("OVERLAP_WITH_EXCLUDED", "warning", b.clip_id, b.recording_id,
                                       f"{a.original_label!r} vs {b.original_label!r} with {a.clip_id}"))
                else:
                    out.append(Finding("OVERLAP_CONFLICT", "warning", b.clip_id, b.recording_id,
                                       f"{a.mapped_label} vs {b.mapped_label} with {a.clip_id}"))

    # recording-level label conflicts
    rl: dict[str, set[str]] = defaultdict(set)
    for a in anns:
        if a.start_s is None and a.mapped_label:
            rl[a.recording_id].add(a.mapped_label)
    for rid, labels in rl.items():
        if len(labels) > 1:
            out.append(Finding("CONFLICTING_RECORDING_LABELS", "error", "", rid, ",".join(sorted(labels))))
    return out


def summarize(findings: list[Finding]) -> dict[str, int]:
    return dict(Counter(f"{f.code}({f.severity})" for f in findings))
