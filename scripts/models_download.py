"""Download and verify the three backbone checkpoints into checkpoints/ (budget-checked, ledgered).

Verification: size from the server, published checksum where one exists (Zenodo MD5, Hugging Face LFS
SHA-256), and SHA-256 recorded for all files. Loading and inference are verified separately by
scripts/models_verify.py.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
import urllib.request

from _common import base_parser, init

from oceansentinel.data.download import Downloader, safe_extract, sha256_file
from oceansentinel.utils.storage import StorageMonitor

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml", "configs/models.yaml"]


def _json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "OceanSentinel-research/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    p = base_parser(__doc__)
    p.add_argument("--model", action="append", default=[])
    args = p.parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "models_download")
    m = cfg.get("models")
    ck = cfg.root / m["checkpoint_dir"]
    dl = Downloader(StorageMonitor(cfg), ck / "download_ledger.jsonl")
    report: dict = {}
    todo = args.model or ["panns_cnn14", "ast", "perch"]

    if "panns_cnn14" in todo:
        c = m["panns_cnn14"]
        rec = _json(f"https://zenodo.org/api/records/{c['zenodo_record']}")
        f = next(x for x in rec["files"] if x["key"] == c["zenodo_key"])
        dest = ck / "panns_cnn14" / c["files"]["weights"]
        dl.fetch(c["source"], dest, "panns_cnn14", int(f["size"]))
        algo, want = f["checksum"].split(":")
        got = md5_file(dest)
        report["panns_cnn14"] = {"file": dest.name, "bytes": dest.stat().st_size, "published": f["checksum"],
                                 "checksum_ok": got == want, "sha256": sha256_file(dest),
                                 "zenodo_license": rec["metadata"].get("license")}

    if "ast" in todo:
        c = m["ast"]
        info = _json(f"https://huggingface.co/api/models/{c['repo_id']}/revision/{c['revision']}?blobs=true")
        sib = {s["rfilename"]: s for s in info["siblings"]}
        out = {"commit": info.get("sha")}
        for role, name in c["files"].items():
            s = sib[name]
            dest = ck / "ast" / name
            url = f"https://huggingface.co/{c['repo_id']}/resolve/{info['sha']}/{name}"
            dl.fetch(url, dest, "ast", int(s["size"]))
            sha = sha256_file(dest)
            want = (s.get("lfs") or {}).get("sha256")
            out[name] = {"bytes": dest.stat().st_size, "sha256": sha,
                         "checksum_ok": (sha == want) if want else "no published sha256 (small git file)"}
        report["ast"] = out

    if "perch" in todo:
        c = m["perch"]
        dest = ck / "perch" / c["files"]["archive"]
        dl.fetch(c["source"], dest, "perch")
        model_dir = ck / "perch" / c["variant"]
        if not (model_dir / "saved_model.pb").exists():
            with tarfile.open(dest) as tf:
                names = [x.name for x in tf.getmembers()]
            safe_extract(dest, model_dir)
        report["perch"] = {"archive": dest.name, "bytes": dest.stat().st_size, "sha256": sha256_file(dest),
                           "checksum_ok": "no checksum published by Kaggle; SHA-256 recorded",
                           "extracted_files": sorted(str(x.relative_to(model_dir)) for x in model_dir.rglob("*")
                                                     if x.is_file())[:40]}
        dest.unlink()   # archive verified + extracted; keep only the extracted SavedModel
        report["perch"]["archive_removed_after_extraction"] = True

    outp = cfg.root / m["reports_dir"] / "checkpoint_download.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(outp.read_text()) if outp.exists() else {}
    old.update(report)
    outp.write_text(json.dumps(old, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
