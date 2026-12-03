"""CLI scripts run end to end against an isolated temp project (no network, no real data folders)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _run(script: str, project: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "OCEANSENTINEL_ROOT": str(project)}
    return subprocess.run([sys.executable, str(SCRIPTS / script), *args], capture_output=True, text=True,
                          env=env, timeout=120)


def test_validate_config_ok(project):
    r = _run("validate_config.py", project, "--override", "configs/backbones/perch.yaml")
    assert r.returncode == 0, r.stderr
    assert "OK:" in r.stdout


def test_validate_config_invalid(project):
    r = _run("validate_config.py", project, "--set", "training.batch_size=0")
    assert r.returncode == 1 and "INVALID CONFIG" in r.stderr


def test_scientific_notation_set_is_numeric(project):
    from oceansentinel.utils.config import load_config
    assert load_config(sets=["storage.target_gb=1e-06"]).get("storage.target_gb") == pytest.approx(1e-6)


def test_storage_report_json_and_exit_codes(project):
    r = _run("storage_report.py", project, "--json", "--save")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["status"] == "OK"
    assert (project / "outputs/reports/storage_report.json").exists()
    (project / "data/raw").mkdir(parents=True)
    (project / "data/raw/big.bin").write_bytes(b"\0" * 20_000)
    r = _run("storage_report.py", project, "--set", "storage.limit_gb=1e-06", "--set", "storage.target_gb=1e-06")
    assert r.returncode == 2 and "OVER_LIMIT" in r.stdout


def test_generate_synthetic_respects_budget(project):
    r = _run("generate_synthetic.py", project, "--set", "storage.limit_gb=1e-06", "--set", "storage.target_gb=1e-06")
    assert r.returncode != 0 and "StorageBudgetError" in r.stderr
    assert not (project / "data/synthetic/manifest.csv").exists()
    r = _run("generate_synthetic.py", project, "--per-class", "1", "--duration", "1")
    assert r.returncode == 0, r.stderr
    assert (project / "data/synthetic/manifest.csv").exists()


@pytest.mark.slow
def test_smoke_test_script(project):
    r = _run("smoke_test.py", project)
    assert r.returncode == 0, r.stderr
    assert "SMOKE TEST PASSED" in r.stdout
    assert not (project / "cache/smoke").exists()  # temp store cleaned up
    assert list((project / "outputs/experiments").glob("*/run.json"))
