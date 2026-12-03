"""Validate inference-hop embeddings against the infer_5s manifest and the Phase 3 train_5s embeddings.

Checks per split: no duplicate window ids, every stored window is in the manifest with identical times,
1 s hop spacing inside each recording (except the documented end-aligned last window), embedding dimension
1536 and finite values, and preprocessing consistency: windows whose start time also exists in the 2.5 s
train_5s grid must have (near-)identical embeddings in both stores.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from _common import base_parser, init

from oceansentinel.embed.store import EmbeddingStore

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml"]


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--split", action="append", default=[])
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "phase6_extract_check")
    root = cfg.root
    with gzip.open(root / "data/processed/windows/infer_5s.csv.gz", "rt", encoding="utf-8") as fh:
        man = {r["window_id"]: r for r in csv.DictReader(fh)}
    report = {}
    for split in args.split or ["val", "test", "unknown_eval", "unlabeled"]:
        path = root / "data/embeddings/infer/perch" / f"{split}.h5"
        if not path.exists():
            report[split] = {"status": "missing"}
            continue
        with EmbeddingStore(path, "r") as st:
            b = st.read()
        ids = list(b.meta["window_id"])
        E = b.embeddings.astype(np.float32)
        r = {"windows": len(ids), "dim": int(E.shape[1]), "finite": bool(np.isfinite(E).all()),
             "duplicates": len(ids) - len(set(ids)),
             "not_in_manifest": sum(1 for w in ids if w not in man),
             "time_mismatch": sum(1 for w, s, e in zip(ids, b.start_s, b.end_s)
                                  if w in man and (abs(float(man[w]["start_s"]) - s) > 1e-3 or abs(float(man[w]["end_s"]) - e) > 1e-3))}
        stored_recs = set(b.recording_id)
        expected = [w for w, m in man.items() if m["split"] == split and m["recording_id"] in stored_recs]
        r["recordings_stored"] = len(stored_recs)
        r["manifest_windows_for_stored_recordings_missing"] = len(set(expected) - set(ids))
        recs_total = {m["recording_id"] for m in man.values() if m["split"] == split}
        r["recordings_not_yet_extracted"] = len(recs_total - stored_recs)
        by = defaultdict(list)
        for s, rid in zip(b.start_s, b.recording_id):
            by[rid].append(float(s))
        bad_hop = 0
        for rid, ss in by.items():
            d = np.diff(sorted(ss))
            bad_hop += int(np.sum(np.abs(d[:-1] - 1.0) > 1e-3)) if len(d) > 1 else 0   # last gap may be end-aligned
        r["hop_violations"] = bad_hop
        # preprocessing consistency with Phase 3 train_5s embeddings
        p3 = root / "data/embeddings/perch" / f"{split}.h5"
        if p3.exists():
            with EmbeddingStore(p3, "r") as st3:
                b3 = st3.read()
            key3 = {(rid, round(float(s), 3)): i for i, (rid, s) in enumerate(zip(b3.recording_id, b3.start_s))}
            pairs = [(i, key3[(rid, round(float(s), 3))]) for i, (rid, s) in enumerate(zip(b.recording_id, b.start_s))
                     if (rid, round(float(s), 3)) in key3]
            if pairs:
                a = E[[i for i, _ in pairs]]
                c = b3.embeddings.astype(np.float32)[[j for _, j in pairs]]
                cos = (a * c).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(c, axis=1))
                r["phase3_consistency"] = {"pairs": len(pairs), "min_cosine": float(cos.min()),
                                           "max_abs_diff": float(np.abs(a - c).max())}
        r["ok"] = (r["dim"] == 1536 and r["finite"] and r["duplicates"] == 0 and r["not_in_manifest"] == 0
                   and r["time_mismatch"] == 0 and r["manifest_windows_for_stored_recordings_missing"] == 0
                   and r["hop_violations"] == 0 and r.get("phase3_consistency", {}).get("min_cosine", 1.0) > 0.999)
        report[split] = r
    out = root / "outputs/reports/phase6"
    out.mkdir(parents=True, exist_ok=True)
    (out / "extraction_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0 if all(v.get("ok", False) for v in report.values() if v.get("status") != "missing") else 1


if __name__ == "__main__":
    sys.exit(main())
