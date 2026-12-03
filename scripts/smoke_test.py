"""End-to-end Phase 0 smoke test (no downloads, no pretrained models).

Steps: config for every backbone -> synthetic dataset -> validation -> load/resample/window for
each backbone spec -> HDF5 store round trip -> experiment record -> storage check.
The "features" written to the store are simple band energies used only to exercise the format;
they are not model embeddings and produce no performance metrics.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from _common import base_parser, init

from oceansentinel.data.audio_io import load_audio
from oceansentinel.data.synthetic import SyntheticEvent, generate_scene, write_synthetic_dataset
from oceansentinel.data.audio_io import save_audio
from oceansentinel.data.validation import validate_audio
from oceansentinel.embed.store import EmbeddingStore
from oceansentinel.preprocess.base import BackboneInputSpec, frame_signal, prepare_waveform
from oceansentinel.utils.config import load_config
from oceansentinel.utils.logging import get_logger
from oceansentinel.utils.storage import StorageMonitor
from oceansentinel.utils.tracking import ExperimentRun

log = get_logger("smoke")
BACKBONES = ("perch", "panns_cnn14", "ast")


def band_energies(frames: np.ndarray, n_bands: int) -> np.ndarray:
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    bands = np.array_split(spec, n_bands, axis=1)
    return np.log10(np.stack([b.mean(axis=1) for b in bands], axis=1) + 1e-10).astype(np.float32)


def main() -> int:
    args = base_parser(__doc__).parse_args()
    cfg = init(args, "smoke_test")
    results: dict[str, object] = {}
    t0 = time.perf_counter()

    with ExperimentRun(cfg, "phase0_smoke", tags={"phase": "0"}) as run:
        # 1. Synthetic dataset at the project default rate.
        sr = cfg.get("audio.target_sample_rate")
        manifest = write_synthetic_dataset(cfg.path("data_synthetic"), sr, per_class=2, duration_s=5.0,
                                           seed=cfg.get("project.seed"))
        root = manifest.parent
        rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
        scene_events = [SyntheticEvent("whale_upsweep", 5.0, 9.0), SyntheticEvent("dolphin_clicks", 20.0, 23.0)]
        scene = save_audio(root / "scene_30s.wav", generate_scene(30.0, sr, scene_events, seed=1), sr)
        results["synthetic_files"] = len(rows) + 1

        # 2. Validation of every file.
        reports = [validate_audio(root / r["path"], cfg.get("audio"), sr) for r in rows]
        reports.append(validate_audio(scene, cfg.get("audio"), sr))
        bad = [r.path for r in reports if not r.ok]
        results["validation_ok"] = len(reports) - len(bad)
        results["validation_failed"] = bad
        if bad:
            raise RuntimeError(f"Synthetic files failed validation: {bad}")

        # 3. Per-backbone preprocessing contract + 4. store round trip.
        tmp_store_dir = cfg.path("cache") / "smoke"
        per_backbone = {}
        for name in BACKBONES:
            bcfg = load_config(args.config, overrides=[*args.override, f"configs/backbones/{name}.yaml"],
                               sets=args.sets)
            spec = BackboneInputSpec.from_config(bcfg.get("backbone"))
            clip = load_audio(scene)
            x = prepare_waveform(clip, spec)
            w = frame_signal(x, spec.sample_rate, spec.window_seconds, spec.hop_seconds)
            assert x.size == int(round(clip.duration_s * spec.sample_rate)), "resampled length mismatch"
            assert w.frames.shape[1] == spec.window_samples
            feats = band_energies(w.frames, spec.embedding_dim if spec.embedding_dim <= 128 else 128)
            store_path = tmp_store_dir / f"{name}.h5"
            with EmbeddingStore(store_path, "w", attrs={"backbone": name, "embedding_dim": feats.shape[1],
                                                         "sample_rate": spec.sample_rate}) as st:
                st.append(feats, "scene_30s", w.start_s, w.end_s)
            with EmbeddingStore(store_path, "r") as st:
                back = st.read()
            assert back.embeddings.shape == feats.shape
            assert np.allclose(back.embeddings.astype(np.float32), feats, atol=1e-2 * np.abs(feats).max())
            per_backbone[name] = {"sample_rate": spec.sample_rate, "window_samples": spec.window_samples,
                                  "n_windows": int(w.frames.shape[0]), "store_rows": len(back.embeddings)}
        shutil.rmtree(tmp_store_dir)  # created by this script only
        results["backbones"] = per_backbone

        # 5. Storage.
        rep = StorageMonitor(cfg).report()
        results["storage_status"] = rep.status
        results["storage_budgeted_mb"] = round(rep.budgeted_bytes / 1024**2, 2)
        results["elapsed_s"] = round(time.perf_counter() - t0, 2)
        run.log_params({"backbones": list(BACKBONES), "synthetic_per_class": 2})
        run.log_metrics({"elapsed_s": results["elapsed_s"], "files_validated": len(reports)}, split="smoke")
        out = cfg.path("reports") / "smoke_test.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        run.log_artifact(out, "report")
        results["run_dir"] = str(run.dir)

    print(json.dumps(results, indent=2))
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
