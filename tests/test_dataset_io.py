"""Downloader (against a local HTTP server, no internet), conversion, readers and the end-to-end pipeline."""

from __future__ import annotations

import csv
import io
import json
import shutil
import tarfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from oceansentinel.data.download import (DownloadError, Downloader, parse_wav_header, pcm_to_int32, safe_extract,
                                         wav_to_flac)
from oceansentinel.data.manifest import MANIFEST_COLUMNS, read_rows
from oceansentinel.data.pipeline_common import contexts
from oceansentinel.data.prepare import run
from oceansentinel.data.sources import SourceContext, orcasound
from oceansentinel.data.taxonomy import Taxonomy
from oceansentinel.utils.config import load_config
from oceansentinel.utils.storage import StorageBudgetError, StorageMonitor


class RangeHandler(SimpleHTTPRequestHandler):
    """Static file server with single-range support (enough to emulate S3 GETs)."""

    def log_message(self, *args):  # keep test output quiet
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        rng = self.headers.get("Range")
        if rng:
            a, b = rng.removeprefix("bytes=").split("-")
            a, b = int(a), min(int(b), len(data) - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            body = data[a:b + 1]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(root)))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.fixture
def downloader(cfg, project):
    return Downloader(StorageMonitor(cfg), project / "data/manifests/ledger.jsonl", retries=0)


# ---------------- WAV parsing / PCM ----------------

@pytest.mark.parametrize("subtype,bits", [("PCM_16", 16), ("PCM_24", 24)])
def test_wav_header_and_pcm_decode(tmp_path, subtype, bits):
    x = (np.random.default_rng(0).standard_normal((1000, 2)) * 0.2).astype(np.float32)
    p = tmp_path / "a.wav"
    sf.write(str(p), x, 8000, subtype=subtype)
    raw = p.read_bytes()
    h = parse_wav_header(raw[:4096], len(raw))
    assert (h["channels"], h["sample_rate"], h["bits_per_sample"], h["frames"]) == (2, 8000, bits, 1000)
    pcm = pcm_to_int32(raw[h["data_offset"]:], bits, 2)
    ref, _ = sf.read(str(p), dtype="int32", always_2d=True)
    assert np.array_equal(pcm, ref)


def test_parse_rejects_non_wav():
    with pytest.raises(DownloadError):
        parse_wav_header(b"NOTAWAVE" * 10, 80)


def test_wav_to_flac_lossless_and_float(tmp_path):
    x = (np.random.default_rng(1).standard_normal(4000) * 0.2).astype(np.float32)
    sf.write(str(tmp_path / "i.wav"), x, 16000, subtype="PCM_16")
    assert wav_to_flac(tmp_path / "i.wav", tmp_path / "i.flac")["conversion"] == "lossless"
    sf.write(str(tmp_path / "f.wav"), x, 16000, subtype="FLOAT")
    info = wav_to_flac(tmp_path / "f.wav", tmp_path / "f.flac")
    assert info["conversion"] == "float_to_pcm24" and info["max_abs_error"] <= 2 ** -23
    sf.write(str(tmp_path / "hot.wav"), x * 10, 16000, subtype="FLOAT")
    with pytest.raises(DownloadError, match="full scale"):
        wav_to_flac(tmp_path / "hot.wav", tmp_path / "hot.flac")
    assert not (tmp_path / "hot.flac").exists()


def test_safe_extract_blocks_traversal(tmp_path):
    arc = tmp_path / "bad.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        data = b"x"
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(DownloadError, match="Unsafe"):
        safe_extract(arc, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


# ---------------- downloader ----------------

def test_fetch_resume_and_ledger(server, downloader, project):
    root, url = server
    payload = bytes(range(256)) * 400
    (root / "f.bin").write_bytes(payload)
    dest = project / "data/raw/x/f.bin"
    part = dest.with_name("f.bin.part")
    part.parent.mkdir(parents=True)
    part.write_bytes(payload[:1000])          # simulate an interrupted transfer
    downloader.fetch(f"{url}/f.bin", dest, "test")
    assert dest.read_bytes() == payload and not part.exists()
    led = downloader.ledger()
    assert led[-1]["bytes"] == len(payload) and len(led[-1]["sha256"]) == 64
    downloader.fetch(f"{url}/f.bin", dest, "test")   # second call is a no-op
    assert len(downloader.ledger()) == 1


def test_fetch_404_and_budget(server, project, cfg):
    root, url = server
    (root / "big.bin").write_bytes(b"\0" * 50_000)
    d = Downloader(StorageMonitor(cfg), project / "l.jsonl", retries=0)
    with pytest.raises(DownloadError, match="404"):
        d.fetch(f"{url}/missing.bin", project / "m.bin", "t")
    tight = load_config(sets=["storage.limit_gb=0.00001", "storage.target_gb=0.00001"])
    d2 = Downloader(StorageMonitor(tight), project / "l.jsonl", retries=0)
    with pytest.raises(StorageBudgetError):
        d2.fetch(f"{url}/big.bin", project / "big.bin", "t")
    assert not (project / "big.bin").exists()


def test_wav_excerpt_is_exact(server, downloader, project):
    root, url = server
    sr = 16000
    x = (np.random.default_rng(2).standard_normal(sr * 10) * 0.1).astype(np.float32)
    sf.write(str(root / "day.wav"), x, sr, subtype="PCM_24")
    dest = project / "data/raw/m/ex.flac"
    downloader.wav_excerpt(f"{url}/day.wav", dest, "mbari", start_s=2.5, duration_s=3.0)
    got, gsr = sf.read(str(dest), dtype="int32")
    ref, _ = sf.read(str(root / "day.wav"), dtype="int32")
    assert gsr == sr and np.array_equal(got, ref[int(2.5 * sr): int(5.5 * sr)])
    with pytest.raises(DownloadError, match="beyond end"):
        downloader.wav_excerpt(f"{url}/day.wav", project / "x.flac", "mbari", 9.0, 5.0)
    assert downloader.ledger()[-1]["extra"]["remote_bytes"] == 3 * sr * 3


# ---------------- readers + end-to-end ----------------

def _write_podcast(raw: Path) -> None:
    rng = np.random.default_rng(3)
    for arch, rows in {
        "ArchA": [("OS_9_27_2017_08_14_00__0001", "2.0", "1.5", "OS_9_27_2017_08_14"),
                  ("OS_9_27_2017_08_14_00__0002", "0", "0.01", "OS_9_27_2017_08_14"),   # negative-only marker
                  ("OS_9_27_2017_09_00_00__0001", "70.0", "2.0", "OS_9_27_2017_09_00")],  # out of range
        "ArchB": [(f"15623{i}_0001", "1.0", "1.0", f"15623{i}") for i in range(10)],
    }.items():
        d = raw / arch
        (d / "audio").mkdir(parents=True)
        with (d / "x.tsv").open("w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["wav_filename", "start_time_s", "duration_s", "location", "date", "data_source_id", "tag"])
            for name, st, du, sess in rows:
                w.writerow([f"{name}.wav", st, du, "Orcasound Lab Hydrophone", "9/27/2017", sess,
                            "?" if name.endswith("2_0001") else "c all" if name.endswith("3_0001") else "call (S1)"])
                sf.write(str(d / "audio" / f"{name}.flac"), rng.standard_normal(20000 * 61) * 0.05, 20000,
                         subtype="PCM_16")
        (d / "_complete").write_text("x")


def _write_humpback(raw: Path) -> None:
    (raw / "audio").mkdir(parents=True)
    (raw / "annotations").mkdir()
    rng = np.random.default_rng(4)
    for i, stem in enumerate(["OS_10_28_2021_18_54_00_", "OS_10_28_2021_19_24_00_", "OS_10_03_2021_19_34_00_",
                              "211026-133018-OS-humpback-clip"]):
        sf.write(str(raw / "audio" / f"{stem}.flac"), rng.standard_normal(16000 * 40) * 0.05, 16000)
        with (raw / "annotations" / f"{stem}.Table.1.selections.txt").open("w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["Selection", "Begin Time (s)", "End Time (s)", "Low Freq (Hz)", "High Freq (Hz)", "Call Type"])
            w.writerow([1, 1.0, 2.0, 100, 500, "Moan"])
            w.writerow([2, 5.0, 6.0, 100, 500, "Whistle"])


@pytest.fixture
def ds_project(project):
    shutil.copy(Path(__file__).resolve().parents[1] / "configs" / "datasets.yaml", project / "configs" / "datasets.yaml")
    raw = project / "data/raw"
    _write_podcast(raw / "orcasound_podcast")
    _write_humpback(raw / "orcasound_humpback")
    vs = raw / "orcasound_vessels"
    for passage in ("Boat_1", "Boat_2", "Ship_1"):
        (vs / passage).mkdir(parents=True)
        sf.write(str(vs / passage / "OS_8_30_2017_13_18_00_.flac"),
                 np.random.default_rng(len(passage)).standard_normal((44100 * 5, 2)) * 0.05, 44100)
    return project


def _ds_cfg(project, podcast_archives=("ArchA", "ArchB")):
    cfg = load_config(overrides=["configs/datasets.yaml"],
                      sets=["datasets.sources.orcasound_sperm_whale.enabled=false",
                            "datasets.sources.mbari_pacific_sound.enabled=false",
                            f"datasets.sources.orcasound_podcast.archives=[{', '.join(a + '.tar.gz' for a in podcast_archives)}]"])
    return cfg


def test_podcast_reader_semantics(ds_project):
    cfg = _ds_cfg(ds_project)
    src, ctx = contexts(cfg, False)["orcasound_podcast"]
    orcasound.TAXONOMY = Taxonomy.from_config(cfg.get("taxonomy"))
    orcasound.SITE_ALIASES = cfg.get("datasets.site_aliases")
    recs, anns = orcasound.read_podcast(src, ctx)
    by = {r.recording_id.split("/")[-1]: r for r in recs}
    assert by["OS_9_27_2017_08_14_00__0001"].site_id == "orcasound_lab"          # alias applied
    assert by["OS_9_27_2017_08_14_00__0001"].recording_date == "2017-09-27"
    assert by["OS_9_27_2017_08_14_00__0001"].recording_start_time == ""          # not fabricated
    assert by["OS_9_27_2017_08_14_00__0002"].species == ""                       # negative-only file
    a = {x.original_label: x for x in anns}
    assert a["call (S1)"].mapped_label == "toothed_whale" and a["call (S1)"].confidence == "human_verified"
    assert a["?"].mapped_label is None and a["?"].confidence == "human_uncertain"
    assert a["c all"].confidence == "human_verified_label_normalized"
    assert not any(x.start_s == 0 and x.end_s == 0.01 for x in anns)             # marker not an event


def test_end_to_end_prepare(ds_project, cfg):
    cfg = _ds_cfg(ds_project)
    out, rep = ds_project / "data/manifests", ds_project / "outputs/reports/dataset"
    s = run(cfg, contexts(cfg, False), out, rep, workers=2)
    assert all(c["passed"] for c in s["leakage_checks"]), [c for c in s["leakage_checks"] if not c["passed"]]
    man = read_rows(out / "manifest.csv")
    assert list(man[0].keys()) == MANIFEST_COLUMNS
    assert {r["split"] for r in man} <= {"train", "val", "test", "excluded", "cross_site_test"}
    findings = {r["code"] for r in read_rows(out / "annotation_findings.csv")}
    assert {"OUT_OF_RANGE", "UNCERTAIN_LABEL"} <= findings
    # the two humpback files from 2021-10-28 are one session -> same split
    hb = {r["recording_id"]: r for r in read_rows(out / "recordings.csv") if r["source_dataset"] == "orcasound_humpback"}
    days = {k: v for k, v in hb.items() if "10_28_2021" in k}
    assert len({v["split"] for v in days.values()}) == 1
    assert (rep / "dataset_summary.json").exists()
    mapping = read_rows(out / "label_mapping.csv")
    assert any(r["original_label"] == "Whistle" and r["mapped_label"] == "" for r in mapping)
    # reproducible
    first = (out / "splits.csv").read_text()
    run(cfg, contexts(cfg, False), out, rep, workers=2)
    assert (out / "splits.csv").read_text() == first
    json.loads((rep / "dataset_summary.json").read_text())
