"""Independent leakage verification of split assignments.

Each check re-derives its evidence from the records (not from the split algorithm's internals), so a
bug in ``splits.py`` would be caught here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from oceansentinel.data.duplicates import DuplicatePair
from oceansentinel.data.manifest import Annotation, Recording
from oceansentinel.data.taxonomy import Taxonomy
from oceansentinel.data.windows import iter_windows

SUPERVISED_SPLITS = {"train", "val", "test", "cross_site_test"}


@dataclass
class CheckResult:
    name: str
    passed: bool
    violations: list[str] = field(default_factory=list)
    detail: str = ""


def _crossing(keyed: dict[str, set[str]]) -> list[str]:
    return [f"{k}: {sorted(v)}" for k, v in keyed.items() if len(v) > 1]


def verify(recs: list[Recording], anns: list[Annotation], pairs: list[DuplicatePair], taxonomy: Taxonomy,
           window_s: float = 5.0, hop_s: float = 2.5) -> list[CheckResult]:
    split = {r.recording_id: r.split for r in recs}
    results: list[CheckResult] = []

    missing = [r.recording_id for r in recs if not r.split or not r.group_id]
    results.append(CheckResult("every_recording_assigned", not missing, missing))

    for name, key in (("group_single_split", lambda r: r.group_id),
                      ("session_single_split", lambda r: f"{r.source_dataset}|{r.session_id}" if r.session_id else ""),
                      ("file_hash_single_split", lambda r: r.sha256)):
        m: dict[str, set[str]] = defaultdict(set)
        for r in recs:
            k = key(r)
            if k:
                m[k].add(r.split)
        v = _crossing(m)
        results.append(CheckResult(name, not v, v))

    for kind in ("exact_audio", "near_duplicate", "time_overlap"):
        v = [f"{p.a} [{split[p.a]}] ~ {p.b} [{split[p.b]}] ({p.score})" for p in pairs
             if p.kind == kind and split.get(p.a) != split.get(p.b)]
        n = sum(1 for p in pairs if p.kind == kind)
        results.append(CheckResult(f"{kind}_pairs_single_split", not v, v, f"{n} pair(s) checked"))

    by_rec: dict[str, list[Annotation]] = defaultdict(list)
    for a in anns:
        by_rec[a.recording_id].append(a)
    bad_holdout = [a.clip_id for a in anns if a.mapped_label in taxonomy.unknown_holdout
                   and split[a.recording_id] in SUPERVISED_SPLITS]
    results.append(CheckResult("unknown_holdout_not_in_supervised_splits", not bad_holdout, bad_holdout[:50]))
    bad_unl = [r.recording_id for r in recs if r.split in SUPERVISED_SPLITS
               and not any(taxonomy.role(a.mapped_label) == "supervised" and not a.exclusion_reason
                           for a in by_rec[r.recording_id])
               and any(a.mapped_label in taxonomy.unlabeled for a in by_rec[r.recording_id])]
    results.append(CheckResult("unlabeled_not_in_supervised_splits", not bad_unl, bad_unl))

    # window inheritance: every window carries its recording's split; no window spans two recordings
    n_windows = defaultdict(int)
    n_uncertain = 0
    wrong: list[str] = []
    for r in recs:
        for w in iter_windows(r, by_rec[r.recording_id], window_s, hop_s):
            n_windows[w.split] += 1
            n_uncertain += w.uncertain
            if w.split != r.split or w.group_id != r.group_id or w.end_s > (r.duration_seconds or 0) + 1e-6:
                wrong.append(f"{r.recording_id}#{w.index}")
    results.append(CheckResult("windows_inherit_recording_split", not wrong, wrong[:50],
                               f"{dict(n_windows)} windows ({window_s}s, hop {hop_s}s); "
                               f"{n_uncertain} flagged uncertain"))

    # cross-site: held-out sites must not appear in train/val/test for the same class
    cs_sites: dict[str, set[str]] = defaultdict(set)
    other_sites: dict[str, set[str]] = defaultdict(set)
    for r in recs:
        labs = {a.mapped_label for a in by_rec[r.recording_id] if taxonomy.role(a.mapped_label) == "supervised"}
        for c in labs:
            (cs_sites if r.split == "cross_site_test" else other_sites if r.split in {"train", "val", "test"}
             else defaultdict(set))[c].add(r.site_id)
    v = [f"{c}: {sorted(cs_sites[c] & other_sites[c])}" for c in cs_sites if cs_sites[c] & other_sites[c]]
    results.append(CheckResult("cross_site_sites_disjoint", not v, v,
                               "; ".join(f"{c}: held-out {sorted(s)}" for c, s in cs_sites.items()) or "no cross-site split"))
    return results
