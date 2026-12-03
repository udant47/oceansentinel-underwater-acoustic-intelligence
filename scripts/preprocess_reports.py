"""Render Phase 2 Markdown reports from the measured JSON outputs (no hand-entered numbers).

Inputs:  data/processed/preprocessing_summary.json, data/processed/recordings_preprocessed.csv,
         outputs/reports/preprocess/experiments.json
Outputs: outputs/reports/preprocess/{QC_REPORT,STATISTICS,EXPERIMENTS,BENCHMARK,STORAGE}.md
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter

from _common import base_parser, init

from oceansentinel.utils.storage import StorageMonitor

CONFIGS = ["configs/datasets.yaml", "configs/preprocess.yaml"]


def table(headers, rows):
    out = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    return "\n".join(out + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main() -> int:
    args = base_parser(__doc__).parse_args()
    args.override = [*CONFIGS, *args.override]
    cfg = init(args, "preprocess_reports")
    proc = cfg.root / cfg.get("preprocess.output_dir")
    rep = cfg.root / cfg.get("preprocess.reports_dir")
    s = json.loads((proc / "preprocessing_summary.json").read_text(encoding="utf-8"))
    e = json.loads((rep / "experiments.json").read_text(encoding="utf-8"))
    metas = list(csv.DictReader((proc / "recordings_preprocessed.csv").open(encoding="utf-8")))

    by_src: dict[str, list[dict]] = {}
    for m in metas:
        by_src.setdefault(m["source_dataset"], []).append(m)
    rows = []
    for src, ms in sorted(by_src.items()):
        f = lambda k: [float(m[k]) for m in ms]  # noqa: E731
        rows.append([src, len(ms), dict(Counter(m["qc_status"] for m in ms)),
                     f"{min(f('qc_rms_dbfs')):.1f} / {sorted(f('qc_rms_dbfs'))[len(ms) // 2]:.1f} / {max(f('qc_rms_dbfs')):.1f}",
                     f"{max(f('qc_peak_dbfs')):.2f}", f"{max(f('qc_clip_ratio')):.2e}", f"{max(f('qc_silence_ratio')):.3f}",
                     f"{max(f('qc_dropout_frames')):.0f}", f"{max(f('qc_max_rms_jump_db')):.1f}",
                     dict(Counter(m["channel_method"] for m in ms))])
    win_rows = [[n, w["windows"], w["by_qc"]] for n, w in s["windows"].items()]
    qc_md = "\n".join([
        "# Audio QC report (measured)", "",
        f"Recordings: {s['recordings']} ({s['audio_hours']} h). Recording QC: {s['recording_qc']}. "
        f"Reasons: {s['recording_qc_reasons'] or 'none'}.", "",
        table(["source", "n", "status", "RMS dBFS min/med/max", "max peak dBFS", "max clip ratio",
               "max silence ratio", "max dropout frames", "max 100 ms jump dB", "channel method"], rows), "",
        "## Window QC", "", table(["window config", "windows", "qc status"], win_rows), "",
        "`uncertain` = window overlaps an uncertain/excluded annotation (label uncertainty, not a signal fault).", "",
        "## Threshold check (Experiment E, train/val only)", "",
        f"Positive windows that an amplitude-based rejection rule would discard: "
        f"{e['E_qc']['positive_windows_lost_by_amplitude_rule']} (n = {e['E_qc']['n_positive_windows']}). "
        "Hence no amplitude rule is used; MBARI audio at about -49 dBFS stays valid.",
    ])
    (rep / "QC_REPORT.md").write_text(qc_md + "\n", encoding="utf-8")

    st_rows = []
    for n, w in s["windows"].items():
        for k, v in w["by_split_status"].items():
            st_rows.append([n, *k.split("/"), v])
    (rep / "STATISTICS.md").write_text("\n".join([
        "# Preprocessing statistics (measured)", "",
        f"Version {s['preprocess_version']}; window manifests in `data/processed/windows/`.", "",
        table(["window config", "split", "label status", "windows"], st_rows), "",
        "## Windows per label (train_5s)", "", table(["labels", "windows"], sorted(s["windows"]["train_5s"]["by_label"].items())),
    ]) + "\n", encoding="utf-8")

    a_rows = []
    for r in e["A_channels"]["recordings"]:
        a_rows.append([r["recording_id"].split(":")[1][:34], r["split"], r["corr"], r["level_diff_db"], r["chosen"],
                       r.get("event_snr_median_db") or r.get("passage_contrast_db_10_1000hz")])
    b_rows = [[pair, m, v["passband_max_err_db"], v["err_at_0.9_nyquist_db"], v["alias_attenuation_min_db"],
               v["edge_leak_rms"], v["s_per_audio_hour"]]
              for pair, d in e["B_resampling"]["synthetic"].items() for m, v in d.items()]
    d = e["D_window_size"]
    (rep / "EXPERIMENTS.md").write_text("\n".join([
        "# Preprocessing experiments (train/val and non-supervised data only; test untouched)", "",
        "## A. Channel handling", "",
        "Humpback: median event-band SNR per method (dB). Vessels: passage contrast, p95-p10 of 1 s RMS in 10-1000 Hz (dB).", "",
        table(["recording", "split", "corr", "level diff dB", "chosen", "per-method result"], a_rows), "",
        "## B. Resampling (synthetic tones)", "",
        table(["rates", "method", "max err <=80% Nyq dB", "err @90% Nyq dB", "alias atten. dB", "edge leak", "s / audio h"], b_rows), "",
        "Energy above target Nyquist in real recordings (fraction): " + json.dumps(e["B_resampling"]["energy_above_nyquist"]), "",
        "## C. Normalisation", "", "```json", json.dumps(e["C_normalization"], indent=1), "```", "",
        "## D. Window size", "", "```json", json.dumps(d, indent=1), "```", "",
        "## E. QC thresholds", "", "```json", json.dumps(e["E_qc"], indent=1), "```", "",
        "## F. Annotation alignment", "", "```json", json.dumps(e["F_alignment"], indent=1), "```",
    ]) + "\n", encoding="utf-8")

    g = e["G_performance"]
    (rep / "BENCHMARK.md").write_text("\n".join([
        "# Performance benchmark (measured on the MSI laptop, CPU)", "",
        f"Full run: {s['recordings']} recordings, {s['audio_hours']} h audio, {s['workers']} workers: "
        f"{s['elapsed_s']} s ({s['s_per_audio_hour']} s per audio hour), peak RSS {s['peak_rss_mb']} MB.", "",
        table(["benchmark", "result"], [[k, v] for k, v in g.items()]),
    ]) + "\n", encoding="utf-8")
    (rep / "STORAGE.md").write_text("# Storage after Phase 2\n\n```\n" + StorageMonitor(cfg).report().format_table()
                                    + f"\n```\n\nWindow manifests: {s['manifest_bytes']} bytes. No audio copies written.\n",
                                    encoding="utf-8")
    print("reports written to", rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
