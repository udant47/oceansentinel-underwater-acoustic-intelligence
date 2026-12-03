"""Model-side services for the dashboard (PyTorch/analysis env).

* ``TFBridge`` runs ``scripts/dashboard_tf_worker.py`` in the TensorFlow environment (Perch cannot be
  imported here) and caches its results on disk.
* ``FrozenPipeline`` applies the *frozen* Phase 4B head, Phase 5 open-set policy, Phase 6 segmentation and
  Phase 7 kNN anomaly detector to new embeddings, reusing the project's own classes. No model is refitted
  on new data; the kNN references are the same training windows as in Phases 5 and 7.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oceansentinel.dashboard.data import DataUnavailable, read_json
from oceansentinel.dashboard.paths import Paths


class BridgeError(RuntimeError):
    pass


class TFBridge:
    def __init__(self, P: Paths, timeout_s: int = 1800) -> None:
        self.P, self.timeout_s = P, timeout_s
        self.script = P.root / "scripts/dashboard_tf_worker.py"

    def available(self) -> tuple[bool, str]:
        local = ("Perch inference needs the full local installation (the .venv-tf TensorFlow environment and the "
                 "checkpoints/perch model, see the README). The public cloud demo shows precomputed results only")
        if not self.P.tf_python.exists():
            return False, f"TensorFlow environment not found. {local}"
        if not self.P.perch_model.exists():
            return False, f"Perch SavedModel checkpoint not found. {local}"
        return True, "TensorFlow environment and Perch checkpoint found"

    def run(self, command: str, input_path: Path, out: Path, **kw) -> dict[str, Any]:
        ok, msg = self.available()
        if not ok:
            raise BridgeError(msg)
        args = [str(self.P.tf_python), "-W", "ignore", str(self.script), command, "--input", str(input_path), "--out", str(out)]
        for k, v in kw.items():
            args += [f"--{k.replace('_', '-')}", str(v)]
        env = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "2", "PYTHONIOENCODING": "utf-8"}
        try:
            cp = subprocess.run(args, capture_output=True, text=True, timeout=self.timeout_s, cwd=str(self.P.root), env=env)
        except subprocess.TimeoutExpired as ex:
            raise BridgeError(f"Perch worker timed out after {self.timeout_s} s") from ex
        lines = [ln for ln in cp.stdout.strip().splitlines() if ln.startswith("{")]
        res = json.loads(lines[-1]) if lines else {}
        if cp.returncode != 0 or "error" in res or not out.exists():
            raise BridgeError(res.get("error") or (cp.stderr.strip().splitlines()[-1] if cp.stderr.strip() else f"worker exit code {cp.returncode}"))
        return res

    # -------------------------------------------------------------- on-demand occlusion (cached)
    def occlusion(self, audio: Path, start_s: float, channel_method: str, recording_id: str = "") -> tuple[dict, dict]:
        key = hashlib.sha1(f"{Path(audio).resolve()}|{start_s:.3f}|{channel_method}|localmean-v1".encode()).hexdigest()[:20]
        d = self.P.cache / "xai"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{key}.npz"
        if not f.exists():
            self.run("occlusion", audio, f, start=start_s, channel_method=channel_method, recording_id=recording_id)
            prune_cache(d, max_files=200)
        with np.load(f) as z:                      # close the file handle (Windows locks open files)
            return {k: z[k] for k in z.files if k != "meta"}, json.loads(str(z["meta"]))


def prune_cache(folder: Path, max_files: int = 200) -> int:
    files = sorted(folder.glob("*.npz"), key=lambda p: p.stat().st_mtime)
    removed = 0
    for p in files[:-max_files] if len(files) > max_files else []:
        p.unlink()
        removed += 1
    return removed


# ----------------------------------------------------------------------------- frozen pipeline on new embeddings

class FrozenPipeline:
    def __init__(self, P: Paths) -> None:
        import csv

        from oceansentinel.anomaly.baseline import reference_mask
        from oceansentinel.anomaly.detectors import KNNAnomaly
        from oceansentinel.events.predictions import FrozenPredictor
        from oceansentinel.train.data import load_dev
        from oceansentinel.utils.config import load_config

        self.P = P
        for f, what in ((P.perch_head, "Phase 4B Perch head"), (P.openset_policy, "Phase 5 policy"), (P.train_store / "train.h5", "training embeddings")):
            if not Path(f).exists():
                raise DataUnavailable(f"{what} not found: {Path(f).as_posix()}")
        cfg = load_config(None, overrides=["configs/training.yaml"])
        recs = {r["recording_id"]: r for r in csv.DictReader(P.recordings.open(encoding="utf-8"))}
        days = {k: v["recording_date"] for k, v in recs.items()}
        self.predictor = FrozenPredictor(P.root, P.train_store, cfg.get("training")["tasks"]["srkw_detection"], days)
        self.fz6 = read_json(P.p6_frozen, "Phase 6 frozen config")
        self.fz7 = read_json(P.p7_frozen, "Phase 7 frozen config")
        d = load_dev(P.train_store, ("train",))
        m = reference_mask(d["meta"], self.fz7["baseline"])
        spec = {k: v for k, v in self.fz7["detector"].items() if k != "family"}
        self.anomaly = KNNAnomaly(**spec).fit(d["layers"]["embedding"][m])

    def windows(self, E: np.ndarray, start_s: np.ndarray, recording_id: str) -> pd.DataFrame:
        o = self.predictor.predict(E)
        s = self.anomaly.score(E)
        return pd.DataFrame({"recording_id": recording_id, "window_id": [f"{recording_id}#{i:06d}" for i in range(len(E))],
                             "start_s": start_s, "end_s": start_s + 5.0, "p_srkw": o["p_srkw"], "unfamiliarity": o["unfamiliarity"],
                             "state": o["state"], "predicted_class": o["predicted_class"], "anomaly_score": s,
                             "anomaly_flag": s >= self.fz7["threshold"], "centre_s": start_s + 2.5})

    def events(self, w: pd.DataFrame) -> pd.DataFrame:
        from oceansentinel.anomaly.temporal import AnomalyEventParams, anomaly_events
        from oceansentinel.events.segmentation import SegParams, flag_overlaps, segment_recording, unfamiliar_segments
        rid = w["recording_id"].iloc[0]
        w = w.sort_values("start_s")
        st, states, p, u = w["start_s"].to_numpy(), w["state"].to_numpy(object), w["p_srkw"].to_numpy(), w["unfamiliarity"].to_numpy()
        prm = SegParams(**self.fz6["segmentation"])
        ev = segment_recording(rid, st, states, p, u, prm)
        sg = unfamiliar_segments(rid, st, states, u, prm.window_s)
        flag_overlaps(ev, sg)
        an = anomaly_events(rid, st, w["anomaly_score"].to_numpy(), AnomalyEventParams(**self.fz7["temporal"]))
        rows = []
        for i, e in enumerate(ev):
            rows.append({"event_id": f"upl-srkw-{i:04d}", "recording_id": rid, "event_type": "srkw_event", "predicted_class": "SRKW call activity (model)",
                         "start_s": e.start_s, "end_s": e.end_s, "raw_start_s": e.raw_start_s, "raw_end_s": e.raw_end_s,
                         "confidence": e.stats["event_confidence"], "p_srkw_mean": e.stats["p_mean"],
                         "unknown_state": "overlaps unfamiliar" if e.stats["overlaps_unfamiliar"] else "known"})
        for i, g in enumerate(sg):
            rows.append({"event_id": f"upl-unf-{i:04d}", "recording_id": rid, "event_type": "unfamiliar_segment", "predicted_class": "potentially unfamiliar",
                         "start_s": g.start_s, "end_s": g.end_s, "raw_start_s": g.start_s, "raw_end_s": g.end_s, "confidence": np.nan,
                         "p_srkw_mean": np.nan, "unknown_state": "potentially unfamiliar"})
        for i, a in enumerate(an):
            rows.append({"event_id": f"upl-anom-{i:04d}", "recording_id": rid, "event_type": "anomaly_event", "predicted_class": "anomalous activity",
                         "start_s": a.start_s, "end_s": a.end_s, "raw_start_s": a.raw_start_s, "raw_end_s": a.raw_end_s, "confidence": np.nan,
                         "p_srkw_mean": np.nan, "unknown_state": "-", "anomaly_score": a.score_mean})
        df = pd.DataFrame(rows, columns=["event_id", "recording_id", "event_type", "predicted_class", "start_s", "end_s", "raw_start_s", "raw_end_s",
                                         "confidence", "p_srkw_mean", "unknown_state", "anomaly_score"])
        df["duration_s"] = df["end_s"] - df["start_s"]
        for i, r in df.iterrows():
            if pd.isna(r["anomaly_score"]):
                m = w[(w["start_s"] >= r["raw_start_s"] - 1e-6) & (w["end_s"] <= r["raw_end_s"] + 1e-6)]
                df.loc[i, "anomaly_score"] = float(m["anomaly_score"].mean()) if len(m) else np.nan
        return df


# ----------------------------------------------------------------------------- uploads (separate from data/)

def safe_upload_name(name: str) -> str:
    """A file name that cannot leave its folder, is not a Windows device name (CON, NUL ...), is not '.'/'..',
    stays short, and keeps a supported audio extension. Raises ValueError for unsupported extensions."""
    from oceansentinel.data.audio_io import SUPPORTED_EXTENSIONS
    base = Path(str(name).replace("\\", "/")).name
    stem, ext = Path(base).stem, Path(base).suffix.lower().strip()
    if not ext and base.lower().strip() in SUPPORTED_EXTENSIONS:      # a bare ".wav"
        stem, ext = "", base.lower().strip()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"unsupported file type {ext or '(none)'}")
    stem = "".join(c for c in stem if c.isalnum() or c in "_-")[:80] or "audio"
    return f"upload_{stem}{ext}"                       # fixed prefix: never a reserved device name, never dots only


def store_upload(P: Paths, name: str, data: bytes) -> Path:
    h = hashlib.sha256(data).hexdigest()[:16]
    d = P.uploads / h
    f = d / safe_upload_name(name)
    if f.resolve().parent != d.resolve() or P.uploads.resolve() not in f.resolve().parents:
        raise RuntimeError("refusing to write outside the upload folder")
    d.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        f.write_bytes(data)
    (d / "meta.json").write_text(json.dumps({"original_name": name, "stored": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
    return f


def list_uploads(P: Paths) -> list[Path]:
    if not P.uploads.exists():
        return []
    return sorted(p for p in P.uploads.iterdir() if p.is_dir())


def clear_uploads(P: Paths) -> int:
    """Delete the dashboard's own upload folder only (never anything under data/)."""
    up = P.uploads.resolve()
    if up.name != "dashboard_uploads" or (P.root / "data").resolve() in up.parents:
        raise RuntimeError("refusing to delete: unexpected upload folder")
    n = len(list_uploads(P))
    if up.exists():
        shutil.rmtree(up)
    up.mkdir(parents=True, exist_ok=True)
    return n
