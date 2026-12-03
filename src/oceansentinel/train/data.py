"""Embedding loading for training with test-set isolation, plus the manifest/HDF5 audit.

``load_dev`` reads only the development splits; asking for ``test`` raises unless ``allow_test=True``
(which no Phase 4A code passes). ``audit`` cross-checks every HDF5 row against the Phase 2 window
manifest and the Phase 1 recording manifest; for the test split it reads metadata only.
"""

from __future__ import annotations

import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

from oceansentinel.embed.analysis import load as _load
from oceansentinel.train.eligibility import recording_table, window_statuses

ALL_SPLITS = ("train", "val", "test", "unknown_eval", "unlabeled")


class TestSetAccessError(RuntimeError):
    __test__ = False  # not a pytest test class
    """Raised when training/evaluation code tries to read test embeddings."""


def load_dev(emb_dir: Path, splits: Iterable[str] = ("train", "val"), allow_test: bool = False) -> dict[str, Any]:
    splits = tuple(splits)
    if "test" in splits and not allow_test:
        raise TestSetAccessError("Phase 4A must not load test embeddings")
    return _load(emb_dir, splits)


def read_meta_only(path: Path) -> dict[str, np.ndarray]:
    """HDF5 metadata columns + recording ids, without touching the embedding datasets."""
    with h5py.File(path, "r") as f:
        dec = lambda a: np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)  # noqa: E731
        out = {k: (dec(f[f"meta/{k}"][:]) if f[f"meta/{k}"].dtype.kind == "O" else f[f"meta/{k}"][:])
               for k in f["meta"].keys()}
        out["recording_id"] = dec(f["recording_id"][:])
        out["start_s"], out["end_s"] = f["start_s"][:], f["end_s"][:]
        out["_rows"] = np.array(f["embeddings"].shape[0])
    return out


def audit(root: Path, emb_dir: Path, window_manifest: Path, recordings_csv: Path,
          tasks_cfg: dict[str, Any]) -> dict[str, Any]:
    with gzip.open(window_manifest, "rt", encoding="utf-8") as fh:
        man = {r["window_id"]: r for r in csv.DictReader(fh)}
    recs = {r["recording_id"]: r for r in csv.DictReader(recordings_csv.open(encoding="utf-8"))}
    res: dict[str, Any] = {"manifest_windows": len(man), "splits": {}, "checks": {}}
    seen: Counter = Counter()
    problems: dict[str, list[str]] = defaultdict(list)
    group_splits: dict[str, set] = defaultdict(set)
    for split in ALL_SPLITS:
        p = emb_dir / f"{split}.h5"
        if not p.exists():
            problems["missing_file"].append(split)
            continue
        m = read_meta_only(p)
        n = int(m["_rows"])
        if any(len(v) != n for k, v in m.items() if k != "_rows"):
            problems["ragged_columns"].append(split)
        for i, wid in enumerate(m["window_id"]):
            seen[wid] += 1
            r = man.get(wid)
            if r is None:
                problems["embedding_without_manifest_window"].append(wid)
                continue
            if r["recording_id"] != m["recording_id"][i]:
                problems["recording_mismatch"].append(wid)
            if abs(float(r["start_s"]) - float(m["start_s"][i])) > 1e-3 or abs(float(r["end_s"]) - float(m["end_s"][i])) > 1e-3:
                problems["time_mismatch"].append(wid)
            for col in ("labels", "label_status", "split", "group_id", "original_labels"):
                if str(r[col]) != str(m[col][i]):
                    problems[f"{col}_mismatch"].append(wid)
            rec = recs.get(r["recording_id"])
            if rec is None or rec["split"] != split or rec["group_id"] != m["group_id"][i]:
                problems["recording_split_or_group_mismatch"].append(wid)
            group_splits[str(m["group_id"][i])].add(split)
        days = Counter(recs[r]["recording_date"] or "(missing)" for r in set(m["recording_id"]))
        row: dict[str, Any] = {
            "windows": n, "recordings": len(set(m["recording_id"])), "groups": len(set(m["group_id"])),
            "sites": dict(Counter(recs[r]["site_id"] or "(missing)" for r in set(m["recording_id"]))),
            "days_by_recording": dict(days),
            "label_status": dict(Counter(m["label_status"])),
            "uncertain_flag": int(np.sum(m["uncertain"])),
            "labels": dict(Counter(m["labels"])),
            "sources": dict(Counter(m["source_dataset"])),
            "groups_by_source": {s: len(set(m["group_id"][m["source_dataset"] == s])) for s in set(m["source_dataset"])},
            "tasks": {},
        }
        for task, tcfg in tasks_cfg.items():
            if tcfg.get("level") == "recording":
                tab = recording_table(m, tcfg)
                row["tasks"][task] = {"recordings": dict(Counter(f"{t['status']}:{t['label']}" for t in tab)),
                                      "groups_by_label": {lab: len({t["group_id"] for t in tab if t["label"] == lab})
                                                          for lab in {t["label"] for t in tab if t["label"]}}}
            else:
                st, lab = window_statuses(m, task, tcfg)
                train = np.isin(st, ["positive", "negative"])
                row["tasks"][task] = {"status": dict(Counter(st)),
                                      "trainable_classes": dict(Counter(lab[train])),
                                      "trainable_groups_by_class": {c: len(set(m["group_id"][train & (lab == c)]))
                                                                    for c in set(lab[train])}}
        res["splits"][split] = row
    dup = [w for w, c in seen.items() if c > 1]
    lost = sorted(set(man) - set(seen))
    res["checks"] = {
        "embeddings_total": sum(seen.values()),
        "duplicate_window_ids": len(dup),
        "manifest_windows_without_embedding": len(lost),
        "groups_in_multiple_splits": [g for g, s in group_splits.items() if len(s) > 1],
        **{k: len(v) for k, v in problems.items()},
        "examples": {k: v[:5] for k, v in problems.items()},
    }
    res["checks"]["all_aligned"] = (not dup and not lost and not problems and not res["checks"]["groups_in_multiple_splits"])
    return res
