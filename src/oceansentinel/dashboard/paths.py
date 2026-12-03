"""Project root resolution and the registry of every artefact the dashboard reads (no hard-coded machine paths)."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """``OCEANSENTINEL_ROOT`` if set, else the nearest parent of this file that holds ``pyproject.toml``."""
    env = os.environ.get("OCEANSENTINEL_ROOT")
    if env:
        return Path(env).resolve()
    for p in Path(__file__).resolve().parents:
        if (p / "pyproject.toml").exists() and (p / "configs").exists():
            return p
    raise FileNotFoundError("OceanSentinel project root not found; set OCEANSENTINEL_ROOT")


class Paths:
    """All inputs (read-only) and the dashboard's own writable folders."""

    def __init__(self, root: Path | None = None) -> None:
        r = Path(root) if root else project_root()
        self.root = r
        # Phase 1-2 metadata
        self.recordings = r / "data/manifests/recordings.csv"
        self.annotations = r / "data/manifests/annotations.csv"
        self.preprocessed = r / "data/processed/recordings_preprocessed.csv"
        self.infer_manifest = r / "data/processed/windows/infer_5s.csv.gz"
        self.infer_store = r / "data/embeddings/infer/perch"
        self.train_store = r / "data/embeddings/perch"
        # models (read-only)
        self.perch_head = r / "outputs/models/phase4b/perch_srkw_selected.joblib"
        self.openset_policy = r / "outputs/models/phase5/openset_policy.joblib"
        self.perch_model = r / "checkpoints/perch/perch_v2_cpu"
        # Phase 4B-8 outputs
        self.p4b = r / "outputs/reports/phase4b/phase4b_results.json"
        self.p5 = r / "outputs/reports/phase5/phase5_results.json"
        self.p6 = r / "outputs/reports/phase6/phase6_results.json"
        self.p6_frozen = r / "outputs/reports/phase6/frozen_event_config.json"
        self.window_predictions = r / "outputs/phase6/window_predictions"
        self.events = r / "outputs/phase6/events"
        self.p7 = r / "outputs/reports/phase7/phase7_results.json"
        self.p7_frozen = r / "outputs/reports/phase7/frozen_anomaly_config.json"
        self.anomaly_scores = r / "outputs/phase7/window_scores"
        self.anomaly_events = r / "outputs/phase7/events"
        self.p8 = r / "outputs/reports/phase8/phase8_results.json"
        self.p8_audit_example = r / "outputs/reports/phase8/audit_perch_example.json"
        self.xai_examples = r / "outputs/phase8/examples.json"
        self.xai_attr = r / "outputs/phase8/attributions"
        self.xai_attr_lm = r / "outputs/phase8/attributions_localmean"
        self.xai_expl = r / "outputs/phase8/explanations"
        self.xai_figures = r / "outputs/phase8/figures"
        # environments
        self.tf_python = r / ".venv-tf/Scripts/python.exe" if os.name == "nt" else r / ".venv-tf/bin/python"
        # dashboard-owned, writable (never inside data/)
        self.uploads = r / "outputs/dashboard_uploads"
        self.cache = r / "outputs/dashboard_cache"
        self.exports = r / "outputs/dashboard_exports"

    def writable(self) -> list[Path]:
        return [self.uploads, self.cache, self.exports]

    def ensure_writable(self) -> None:
        for p in self.writable():
            p.mkdir(parents=True, exist_ok=True)
