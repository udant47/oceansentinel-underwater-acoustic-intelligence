"""End-to-end dataset preparation from local files (no downloads).

read sources -> integrity audit -> hashes + fingerprints -> duplicates/overlaps -> annotation
validation -> groups -> splits -> leakage verification -> statistics -> manifests + reports.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from oceansentinel.data import annotations as annval
from oceansentinel.data.duplicates import (DuplicatePair, audio_content_hash, exact_duplicates, fingerprint,
                                           near_duplicates, time_overlaps)
from oceansentinel.data.integrity import audit_all
from oceansentinel.data.leakage import verify
from oceansentinel.data.manifest import (Annotation, MANIFEST_COLUMNS, Recording, flat_manifest_rows,
                                         write_annotations, write_recordings, write_rows)
from oceansentinel.data.sources import SourceContext, orcasound, registry
from oceansentinel.data.splits import assign_splits, build_groups
from oceansentinel.data.stats import class_stats, source_stats, split_stats
from oceansentinel.data.taxonomy import Taxonomy
from oceansentinel.utils.config import Config
from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)


def read_all(contexts: dict[str, tuple[dict, SourceContext]], taxonomy: Taxonomy,
             site_aliases: dict[str, str] | None = None) -> tuple[list[Recording], list[Annotation]]:
    orcasound.TAXONOMY = taxonomy
    orcasound.SITE_ALIASES = dict(site_aliases or {})
    recs: list[Recording] = []
    anns: list[Annotation] = []
    reg = registry()
    for name, (src, ctx) in contexts.items():
        r, a = reg[name][1](src, ctx)
        log.info("Read source", extra={"source": name, "recordings": len(r), "annotations": len(a)})
        recs += r
        anns += a
    return recs, anns


def run(cfg: Config, contexts: dict[str, tuple[dict, SourceContext]], out_dir: Path, reports_dir: Path,
        workers: int = 4) -> dict[str, Any]:
    timings: dict[str, float] = {}

    def timed(name: str, t0: float) -> None:
        timings[name] = round(time.perf_counter() - t0, 2)

    tax = Taxonomy.from_config(cfg.get("taxonomy"))
    sp = cfg.get("splits")
    t0 = time.perf_counter()
    recs, anns = read_all(contexts, tax, cfg.get("datasets.site_aliases", {}))
    timed("read_sources_and_hash", t0)
    if not recs:
        raise RuntimeError("No local recordings found; run scripts/dataset_acquire.py first")

    t0 = time.perf_counter()
    integrity = audit_all(recs, cfg.root, cfg.get("audio"), workers)
    timed("integrity_audit", t0)

    readable = [r for r in recs if r.quality_status != "error"]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        chashes = dict(zip([r.recording_id for r in readable],
                           pool.map(lambda r: audio_content_hash(cfg.root / r.file_path), readable)))
        fps = dict(zip([r.recording_id for r in readable],
                       pool.map(lambda r: fingerprint(cfg.root / r.file_path), readable)))
    timed("content_hash_and_fingerprint", t0)
    for r in readable:
        r.extra["audio_sha256"] = chashes[r.recording_id]
        r.extra["fingerprint_frames"] = len(fps[r.recording_id])

    by_id = {r.recording_id: r for r in recs}
    pairs: list[DuplicatePair] = exact_duplicates(recs, chashes)
    # candidate pairs: same site or same source (where shared audio can plausibly occur)
    cand = [(a.recording_id, b.recording_id) for i, a in enumerate(readable) for b in readable[i + 1:]
            if (a.site_id and a.site_id == b.site_id) or a.source_dataset == b.source_dataset]
    t0 = time.perf_counter()
    pairs += near_duplicates(fps, float(sp["near_duplicate_threshold"]), candidates=cand)
    timed(f"near_duplicate_search_{len(cand)}_pairs", t0)
    pairs += time_overlaps(recs)
    for p in pairs:  # flag, never delete
        for rid in (p.a, p.b):
            rr = by_id[rid]
            tag = f"{p.kind.upper()}(review)"
            if tag not in rr.quality_issues:
                rr.quality_issues = ";".join(filter(None, [rr.quality_issues, tag]))

    findings = annval.validate_annotations(recs, anns)
    for r in recs:
        if r.quality_status == "error" and not r.exclusion_reason:
            r.exclusion_reason = f"integrity error: {r.quality_issues}"

    t0 = time.perf_counter()
    group_of = build_groups(recs, pairs)
    split_info = assign_splits(recs, anns, group_of, tax, sp["fractions"], int(sp["seed"]),
                               bool(sp.get("cross_site_holdout", True)))
    timed("grouping_and_splits", t0)
    checks = verify(recs, anns, pairs, tax)

    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    n_rec = write_recordings(out_dir / "recordings.csv", recs)
    n_ann = write_annotations(out_dir / "annotations.csv", anns)
    n_man = write_rows(out_dir / "manifest.csv", flat_manifest_rows(recs, anns), MANIFEST_COLUMNS)
    write_rows(out_dir / "splits.csv", ({"recording_id": r.recording_id, "group_id": r.group_id, "split": r.split,
                                         "source_dataset": r.source_dataset, "site_id": r.site_id} for r in recs),
               ["recording_id", "group_id", "split", "source_dataset", "site_id"])
    write_rows(out_dir / "duplicate_pairs.csv", (asdict(p) for p in pairs), ["a", "b", "kind", "score"])
    write_rows(out_dir / "annotation_findings.csv", (asdict(f) for f in findings),
               ["code", "severity", "clip_id", "recording_id", "detail"])
    label_map = sorted({(r.source_dataset, a.original_label, a.mapped_label or "", a.exclusion_reason.split(":")[0]
                         if a.exclusion_reason else "")
                        for a in anns for r in [by_id[a.recording_id]]})
    write_rows(out_dir / "label_mapping.csv",
               ({"source_dataset": s, "original_label": o, "mapped_label": m, "role": tax.role(m or None),
                 "excluded_because": e} for s, o, m, e in label_map),
               ["source_dataset", "original_label", "mapped_label", "role", "excluded_because"])
    (out_dir / "recording_extra.json").write_text(
        json.dumps({r.recording_id: r.extra for r in recs}, indent=1, default=str), encoding="utf-8")

    summary = {
        "counts": {"recordings": n_rec, "annotations": n_ann, "manifest_rows": n_man},
        "integrity": integrity,
        "duplicates": {k: sum(1 for p in pairs if p.kind == k)
                       for k in ("exact_file", "exact_audio", "near_duplicate", "time_overlap")},
        "annotation_findings": annval.summarize(findings),
        "classes": class_stats(recs, anns, tax),
        "splits": split_stats(recs, anns, tax),
        "sources": source_stats(recs),
        "split_notes": split_info["notes"],
        "cross_site": split_info["cross_site"],
        "n_groups": split_info["n_groups"],
        "leakage_checks": [asdict(c) for c in checks],
        "timings_s": timings,
        "excluded_recordings": [{"recording_id": r.recording_id, "reason": r.exclusion_reason}
                                for r in recs if r.exclusion_reason],
    }
    (reports_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
