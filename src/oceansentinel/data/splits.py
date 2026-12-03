"""Leakage-resistant, recording-group-level split assignment.

1. Build groups with union-find over: shared ``session_id``, exact duplicates (file or decoded
   audio), near-duplicates (fingerprints) and same-site time overlaps. Every window later cut from a
   recording inherits its recording's split, so a group can never straddle splits.
2. Route groups by label role: unknown-holdout -> ``unknown_eval``; unlabeled-only -> ``unlabeled``;
   no usable labels -> ``excluded``.
3. Optional cross-site holdout: for a class recorded at >= 2 sites, the site with the fewest units
   (that still leaves >= 2 groups elsewhere) is moved whole to ``cross_site_test``.
4. Remaining supervised groups are assigned greedily, rarest class first and largest groups first,
   to the split with the largest deficit against the target fractions (per class, in label units).
   Ties are broken with a seeded RNG, so the result is reproducible.
Exact percentages are secondary: grouping always wins.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from oceansentinel.data.duplicates import DuplicatePair
from oceansentinel.data.manifest import Annotation, Recording
from oceansentinel.data.taxonomy import Taxonomy

SPLITS = ("train", "val", "test")
NON_EXHAUSTIVE_SCOPES = frozenset({"", "none", "recording_level"})


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)   # deterministic representative


@dataclass
class Group:
    group_id: str
    recording_ids: list[str]
    units: Counter = field(default_factory=Counter)   # supervised class -> label units
    roles: set[str] = field(default_factory=set)
    sites: set[str] = field(default_factory=set)


def build_groups(recs: list[Recording], pairs: list[DuplicatePair]) -> dict[str, str]:
    """recording_id -> group_id."""
    uf = UnionFind(r.recording_id for r in recs)
    by_session: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        if r.session_id:
            by_session[f"{r.source_dataset}|{r.session_id}"].append(r.recording_id)
    for ids in by_session.values():
        for other in ids[1:]:
            uf.union(ids[0], other)
    known = set(uf.parent)
    for p in pairs:
        if p.a in known and p.b in known:
            uf.union(p.a, p.b)
    roots = sorted({uf.find(r.recording_id) for r in recs})
    gid = {root: f"g{i:04d}" for i, root in enumerate(roots)}
    return {r.recording_id: gid[uf.find(r.recording_id)] for r in recs}


def label_units(a: Annotation) -> float:
    """Units used for balancing: one per event / recording-level label."""
    return 1.0


def assign_splits(recs: list[Recording], anns: list[Annotation], group_of: Mapping[str, str],
                  taxonomy: Taxonomy, fractions: Mapping[str, float], seed: int,
                  cross_site_holdout: bool = True) -> dict[str, object]:
    rng = random.Random(seed)
    by_rec = {r.recording_id: r for r in recs}
    groups: dict[str, Group] = {}
    for r in recs:
        g = groups.setdefault(group_of[r.recording_id], Group(group_of[r.recording_id], []))
        g.recording_ids.append(r.recording_id)
        if r.site_id:
            g.sites.add(r.site_id)
    usable_by_rec: Counter = Counter()
    for a in anns:
        if a.exclusion_reason or by_rec[a.recording_id].exclusion_reason:
            continue
        g = groups[group_of[a.recording_id]]
        role = taxonomy.role(a.mapped_label)
        g.roles.add(role)
        if role == "supervised":
            g.units[a.mapped_label] += label_units(a)
            usable_by_rec[a.recording_id] += 1
    # Exhaustively annotated files with no usable event are genuine negatives for that label set
    # (e.g. Pod.Cast files with no SRKW call). They join the supervised splits as "negative:<scope>".
    for r in recs:
        if (r.annotation_scope not in NON_EXHAUSTIVE_SCOPES and not r.exclusion_reason
                and usable_by_rec[r.recording_id] == 0):
            g = groups[group_of[r.recording_id]]
            g.roles.add("supervised")
            g.units[f"negative:{r.annotation_scope}"] += 1

    split_of_group: dict[str, str] = {}
    notes: list[str] = []
    for g in groups.values():
        if "unknown_holdout" in g.roles:
            split_of_group[g.group_id] = "unknown_eval"
            if "supervised" in g.roles:
                notes.append(f"{g.group_id}: mixes holdout and supervised labels; kept out of supervised splits")
        elif "supervised" not in g.roles:
            split_of_group[g.group_id] = "unlabeled" if "unlabeled" in g.roles else "excluded"

    sup = [g for g in groups.values() if g.group_id not in split_of_group]

    # cross-site holdout
    cross_site: dict[str, str] = {}
    if cross_site_holdout:
        for cls in taxonomy.supervised:
            site_units: Counter = Counter()
            site_groups: dict[str, list[Group]] = defaultdict(list)
            for g in sup:
                if g.units.get(cls) and len(g.sites) == 1:
                    s = next(iter(g.sites))
                    site_units[s] += g.units[cls]
                    site_groups[s].append(g)
            if len(site_units) < 2:
                notes.append(f"cross-site: '{cls}' recorded at {len(site_units)} site(s); infeasible")
                continue
            for site, _ in sorted(site_units.items(), key=lambda kv: (kv[1], kv[0])):
                remaining = sum(len(v) for s, v in site_groups.items() if s != site)
                if remaining >= 2:
                    cross_site[cls] = site
                    for g in site_groups[site]:
                        if g.group_id not in split_of_group:
                            split_of_group[g.group_id] = "cross_site_test"
                    notes.append(f"cross-site: '{cls}' site '{site}' held out ({site_units[site]:.0f} units)")
                    break
            else:
                notes.append(f"cross-site: '{cls}' has too few groups outside any single site; infeasible")
        sup = [g for g in sup if g.group_id not in split_of_group]

    # greedy stratified assignment
    totals: Counter = Counter()
    for g in sup:
        totals.update(g.units)
    have: dict[str, Counter] = {s: Counter() for s in SPLITS}
    order = sorted(sup, key=lambda g: (min(totals[c] for c in g.units), -sum(g.units.values()), g.group_id))
    for g in order:
        primary = max(g.units, key=lambda c: (g.units[c] / totals[c], c))
        def deficit(s: str) -> float:   # absolute shortfall in units: big groups land in train first
            return fractions[s] * totals[primary] - have[s][primary]
        pool = list(SPLITS)
        # coverage first: once train has this class, fill val/test that have none of it yet
        empty = [s for s in SPLITS if have[s][primary] == 0]
        if have["train"][primary] > 0 and empty:
            pool = empty
        best = max(deficit(s) for s in pool)
        choices = [s for s in pool if abs(deficit(s) - best) < 1e-9]
        split = rng.choice(sorted(choices))
        split_of_group[g.group_id] = split
        have[split].update(g.units)
    for cls in taxonomy.supervised:
        n_groups = sum(1 for g in groups.values() if g.units.get(cls))
        if 0 < n_groups < 3:
            notes.append(f"'{cls}' has only {n_groups} independent group(s); train/val/test cannot all contain it")

    for r in recs:
        r.group_id = group_of[r.recording_id]
        r.split = split_of_group[r.group_id]
    return {"cross_site": cross_site, "notes": notes, "n_groups": len(groups),
            "split_of_group": split_of_group}
