"""Phase 10 release checks: headline numbers, reproduced metrics and integrity evidence stay consistent.

These read the project's real outputs (skipped when absent) and the Phase 10 audit evidence in
outputs/reports/phase10/ (produced by scripts/phase10_audit.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "outputs/reports/phase10"
needs = pytest.mark.skipif(not (ROOT / "outputs/phase6/window_predictions/val.csv.gz").exists(), reason="project outputs missing")


@needs
def test_dashboard_headline_numbers():
    from oceansentinel.dashboard import data as D
    from oceansentinel.dashboard.paths import Paths
    P = Paths(ROOT)
    rec, ann = D.load_recordings(P), D.load_annotations(P)
    w = D.load_windows(P)
    e = D.load_events(P, w, ann)
    s = D.overview_stats(rec, w, e)
    assert (s["recordings"], s["recordings_with_predictions"], s["windows_scored"]) == (113, 59, 15155)
    assert (s["srkw_events"], s["unfamiliar_segments"], s["anomaly_events"]) == (112, 760, 469)
    assert (s["unfamiliar_windows"], s["anomalous_windows"]) == (6169, 8290)
    assert abs(s["hours"] - 8.444) < 0.001
    assert not rec.loc[~rec["has_predictions"], "recording_id"].isin(w["recording_id"]).any()   # training recordings unscored


@pytest.mark.skipif(not (EV / "metric_reproduction.json").exists(), reason="run phase10_audit --stage metrics")
def test_reported_metrics_reproduce():
    m = json.loads((EV / "metric_reproduction.json").read_text())
    for split in ("val", "test"):
        r, rep = m[f"classification_{split}"]["recomputed"], m[f"classification_{split}"]["reported"]
        assert abs(r["pr_auc"] - rep["pr_auc"]) < 1e-3 and abs(r["macro_f1"] - rep["macro_f1"]) < 1e-3
        assert abs(r["recall_srkw"] - rep["recall"]) < 1e-3 and abs(r["fpr"] - rep["fpr"]) < 1e-3
        for t in ("0.1", "0.3", "0.5"):
            a, b = m[f"events_{split}"]["recomputed"][t], m[f"events_{split}"]["reported"][t]
            assert (a["tp"], a["fp"], a["fn"]) == (b["tp"], b["fp"], b["fn"])
    o = m["openset_test"]
    assert abs(o["recomputed"]["auroc"] - o["reported"]["auroc"]) < 1e-9
    for k in ("anomaly_val", "anomaly_test"):
        assert abs(m[k]["recomputed"]["primary"] - m[k]["reported"]["primary"]) < 1e-9
    x = m["xai"]
    assert x["recomputed"]["n_windows"] == 48 and x["recomputed"]["recordings"] == 18
    assert abs(x["recomputed"]["mean_paired_drop"] - x["reported"]["mean_paired_drop"]) < 1e-6


@pytest.mark.skipif(not (EV / "data_integrity.json").exists(), reason="run phase10_audit --stage data")
def test_integrity_evidence_clean():
    d = json.loads((EV / "data_integrity.json").read_text())
    for k in ("duplicate_recording_ids", "missing_files", "unreadable", "sr_or_channel_mismatch", "duration_mismatch",
              "sha256_mismatch", "groups_in_multiple_splits", "annotations_unknown_recording", "annotations_invalid_interval"):
        assert d[k] == [], k
    assert all(v["split_differs_from_recording"] == 0 for v in d["window_manifests"].values())
    assert all(v["wrong_split"] == 0 and v["duplicate_window_ids"] == 0 for v in d["embedding_stores"].values())
    allowed = {"scripts/phase5_run.py", "scripts/phase7_run.py", "scripts/phase10_audit.py", "src/oceansentinel/train/data.py"}
    assert {s.split(":")[0] for s in d["allow_test_true_call_sites"]} <= allowed        # no new test-data access paths


@pytest.mark.skipif(not (EV / "pipeline_validation.json").exists(), reason="run phase10_audit --stage pipeline")
def test_pipeline_cases_reproduce_stored_outputs():
    p = json.loads((EV / "pipeline_validation.json").read_text())
    for k in ("case1_normal_val", "case2_with_events", "case3_unfamiliar", "case4_anomalous", "case5_long", "case6_unlabelled"):
        c = p[k]
        assert c["windows"] == c["expected_windows"] == c["stored_windows"] and c["times_match"] and c["embedding_dim"] == 1536
        assert c["state_agreement"] > 0.995 and c["anomaly_flag_agreement"] > 0.995
        assert all(v["recomputed"] == v["stored"] for v in c["events"].values())
    u = p["case7_upload"]
    assert all(u[k]["rejected"] for k in ("corrupt", "empty", "unsupported", "too_short"))
    assert u["wav"]["valid"] and u["flac"]["valid"] and u["tf_env_missing"]["available"][0] is False
