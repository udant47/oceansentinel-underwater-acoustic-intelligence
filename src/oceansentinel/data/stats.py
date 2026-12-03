"""Measured dataset statistics per class, split, source and site."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from oceansentinel.data.manifest import Annotation, Recording
from oceansentinel.data.taxonomy import Taxonomy


def class_stats(recs: list[Recording], anns: list[Annotation], taxonomy: Taxonomy) -> dict[str, dict[str, Any]]:
    by_id = {r.recording_id: r for r in recs}
    out: dict[str, dict[str, Any]] = {}
    per: dict[str, list[Annotation]] = defaultdict(list)
    for a in anns:
        if a.mapped_label and not a.exclusion_reason and not by_id[a.recording_id].exclusion_reason:
            per[a.mapped_label].append(a)
    for cls, items in sorted(per.items()):
        rids = sorted({a.recording_id for a in items})
        rs = [by_id[i] for i in rids]
        events = [a for a in items if a.start_s is not None]
        out[cls] = {
            "role": taxonomy.role(cls),
            "recordings": len(rids),
            "events": len(events),
            "recording_level_labels": len(items) - len(events),
            "event_seconds": round(sum(a.end_s - a.start_s for a in events), 2),  # type: ignore[operator]
            "audio_hours": round(sum(r.duration_seconds or 0 for r in rs) / 3600, 3),
            "sites": sorted({r.site_id for r in rs if r.site_id}),
            "sources": sorted({r.source_dataset for r in rs}),
            "groups": len({r.group_id for r in rs}),
            "storage_mb": round(sum(r.size_bytes or 0 for r in rs) / 1e6, 1),
            "confidence": dict(Counter(a.confidence for a in items)),
            "original_labels": dict(Counter(a.original_label for a in items).most_common()),
        }
    return out


def split_stats(recs: list[Recording], anns: list[Annotation], taxonomy: Taxonomy) -> dict[str, Any]:
    by_id = {r.recording_id: r for r in recs}
    table: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for a in anns:
        if a.mapped_label and not a.exclusion_reason and not by_id[a.recording_id].exclusion_reason:
            s = by_id[a.recording_id].split
            table[s][a.mapped_label]["units"] += 1
            table[s][a.mapped_label]["event_ms"] += int(1000 * ((a.end_s or 0) - (a.start_s or 0)))
    rec_tab: dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        rec_tab[r.split]["recordings"] += 1
        rec_tab[r.split]["seconds"] += int(r.duration_seconds or 0)
    usable = {a.recording_id for a in anns if a.mapped_label and not a.exclusion_reason}
    neg = Counter(r.split for r in recs if r.annotation_scope not in ("", "none", "recording_level")
                  and r.recording_id not in usable and not r.exclusion_reason)
    groups = defaultdict(set)
    sites = defaultdict(set)
    for r in recs:
        groups[r.split].add(r.group_id)
        sites[r.split].add(r.site_id)
    return {
        s: {"recordings": rec_tab[s]["recordings"], "groups": len(groups[s]), "hours": round(rec_tab[s]["seconds"] / 3600, 3),
            "sites": sorted(x for x in sites[s] if x),
            "negative_only_recordings": neg[s],
            "classes": {c: {"units": v["units"], "event_seconds": round(v["event_ms"] / 1000, 1)}
                        for c, v in sorted(table[s].items())}}
        for s in sorted(rec_tab)
    }


def source_stats(recs: list[Recording]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src in sorted({r.source_dataset for r in recs}):
        rs = [r for r in recs if r.source_dataset == src]
        out[src] = {"recordings": len(rs), "hours": round(sum(r.duration_seconds or 0 for r in rs) / 3600, 3),
                    "storage_mb": round(sum(r.size_bytes or 0 for r in rs) / 1e6, 1),
                    "sample_rates": dict(Counter(r.sample_rate for r in rs)),
                    "channels": dict(Counter(r.channels for r in rs)),
                    "formats": dict(Counter(r.file_format for r in rs)),
                    "sites": dict(Counter(r.site_id or "(missing)" for r in rs)),
                    "license": sorted({r.license for r in rs})}
    return out
