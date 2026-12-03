"""Checks for the public repository and the Streamlit Community Cloud deployment (precomputed-results mode)."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from oceansentinel.dashboard.paths import Paths, project_root

ROOT = project_root()
DEMO_AUDIO = [
    "data/raw/orcasound_podcast/OrcasoundLab07052019_PodCastRound2/audio/1562337136_0005.flac",
    "data/raw/orcasound_podcast/OrcasoundLab07052019_PodCastRound2/audio/1562337136_000c.flac",
    "data/raw/orcasound_podcast/OrcasoundLab07052019_PodCastRound2/audio/1562344334_0005.flac",
    "data/raw/orcasound_podcast/OrcasoundLab07052019_PodCastRound2/audio/1562344334_000c.flac",
    "data/raw/orcasound_podcast/OrcasoundLab07052019_PodCastRound2/audio/1562344334_000d.flac",
    "data/raw/orcasound_podcast/OrcasoundLab09272017_Test/audio/OS_9_27_2017_08_30_00__0001.flac",
]


def _reqs(p: Path) -> list[str]:
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def test_cloud_requirements_pinned_identical_and_framework_free():
    a, b = _reqs(ROOT / "requirements-cloud.txt"), _reqs(ROOT / "deploy/requirements.txt")
    assert a == b
    assert all("==" in r for r in a)
    names = {r.split("==")[0].lower() for r in a}
    assert not names & {"torch", "tensorflow", "tensorflow-cpu", "transformers", "jax"}
    # the frozen joblib models must be unpickled with the versions they were saved with
    assert {"scikit-learn==1.9.1", "numpy==2.4.6"} <= set(a)


def test_wrapper_has_no_logic_or_absolute_paths():
    w = (ROOT / "deploy/streamlit_app.py").read_text(encoding="utf-8")
    assert "runpy.run_path" in w and "oceansentinel\" / \"dashboard\" / \"app.py" in w
    assert ":\\" not in w.replace("\\\\Scripts", "") and "/Users/" not in w and "/home/" not in w
    assert "import streamlit" not in w           # set_page_config stays the first Streamlit call (in app.py)
    assert (ROOT / "src/oceansentinel/dashboard/app.py").exists()


def _git_ignored(paths: list[Path]) -> list[str]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git not available")
    rel = [p.relative_to(ROOT).as_posix() for p in paths]
    cp = subprocess.run(["git", "check-ignore", "--no-index", *rel], cwd=ROOT, capture_output=True, text=True)
    return [ln for ln in cp.stdout.splitlines() if ln.strip()]


def test_every_dashboard_artefact_is_published():
    P = Paths(ROOT)
    files = [P.recordings, P.annotations, P.preprocessed, P.infer_manifest, ROOT / "data/processed/windows/train_5s.csv.gz",
             P.train_store / "train.h5", P.perch_head, P.openset_policy, P.p4b, P.p5, P.p6, P.p6_frozen, P.p7, P.p7_frozen,
             P.p8, P.p8_audit_example, P.xai_examples, *sorted(P.infer_store.glob("*.h5"))]
    for d in [P.window_predictions, P.events, P.anomaly_scores, P.anomaly_events, P.xai_attr, P.xai_attr_lm, P.xai_expl]:
        files += sorted(x for x in d.rglob("*") if x.is_file())
    files += [ROOT / f for f in DEMO_AUDIO]
    missing = [f.relative_to(ROOT).as_posix() for f in files if not f.exists()]
    assert not missing, missing
    assert _git_ignored(files) == []


def test_large_and_private_material_is_not_published():
    probe = [ROOT / p for p in [".venv/x", ".venv-tf/x", "checkpoints/perch/x", ".env", ".streamlit/secrets.toml",
                                 "kaggle.json", "data/raw/orcasound_vessels/x.flac", "data/embeddings/ast/train.h5",
                                 "data/embeddings/perch/val.h5", "data/manifests/download_ledger.jsonl", "outputs/logs/x.log",
                                 "outputs/dashboard_uploads/x.wav", "outputs/phase10_tmp/x", "outputs/reports/hardware_audit.json",
                                 "data/raw/orcasound_podcast/OrcasoundLab07052019_PodCastRound2/audio/1562337136_0006.flac"]]
    assert len(_git_ignored(probe)) == len(probe)


def test_demo_audio_matches_manifest_and_licence():
    rec = pd.read_csv(ROOT / "data/manifests/recordings.csv").set_index("file_path")
    for f in DEMO_AUDIO:
        r = rec.loc[f]
        assert r["license"] == "CC BY-NC-SA 4.0" and r["split"] in {"val", "test"}
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == r["sha256"]
    assert (ROOT / "data/raw/orcasound_podcast/DEMO_AUDIO_ATTRIBUTION.md").exists()


def test_missing_audio_is_reported_without_local_paths(tmp_path, monkeypatch):
    from oceansentinel.dashboard import state as S
    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(S, "paths", lambda: Paths(tmp_path))
    monkeypatch.setattr(S, "channel_stats", lambda: {})
    with pytest.raises(S.AudioNotPublished) as ei:
        S.segment.__wrapped__("data/raw/x/y.flac", 0.0, 5.0, "first", "rec:y")
    assert str(tmp_path) not in str(ei.value) and "local installation" in str(ei.value)


def test_tf_unavailable_message_has_no_local_paths(tmp_path):
    from oceansentinel.dashboard.services import TFBridge
    (tmp_path / "configs").mkdir()
    ok, msg = TFBridge(Paths(tmp_path)).available()
    assert not ok and str(tmp_path) not in msg and "full local installation" in msg
