"""Markdown reports rendered from the measured ``dataset_summary.json`` (no hand-entered numbers)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from oceansentinel.utils.storage import StorageReport


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_markdown_reports(s: dict[str, Any], storage: StorageReport, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []

    cls = s["classes"]
    stats_md = ["# Dataset statistics (measured)", "",
                "## Per class", "",
                _table(["class", "role", "recordings", "events", "rec-level labels", "event s", "audio h",
                        "groups", "sites", "sources", "MB"],
                       [[c, v["role"], v["recordings"], v["events"], v["recording_level_labels"], v["event_seconds"],
                         v["audio_hours"], v["groups"], ", ".join(v["sites"]), ", ".join(v["sources"]),
                         v["storage_mb"]] for c, v in cls.items()]),
                "", "## Annotation confidence per class", "",
                _table(["class", "confidence counts"], [[c, v["confidence"]] for c, v in cls.items()]),
                "", "## Original labels per class", "",
                _table(["class", "original label counts"], [[c, v["original_labels"]] for c, v in cls.items()]),
                "", "## Per source", "",
                _table(["source", "recordings", "hours", "MB", "sample rates", "channels", "sites", "licence"],
                       [[k, v["recordings"], v["hours"], v["storage_mb"], v["sample_rates"], v["channels"], v["sites"],
                         ", ".join(v["license"])] for k, v in s["sources"].items()])]
    p = out / "DATASET_STATISTICS.md"
    p.write_text("\n".join(stats_md) + "\n", encoding="utf-8")
    paths.append(p)

    integ = s["integrity"]
    q_md = ["# Dataset quality report (measured)", "",
            f"Files audited: {integ['files']}", "",
            "## Quality status", "", _table(["status", "files"], [[k, v] for k, v in integ["status_counts"].items()]),
            "", "## Issue codes", "", _table(["issue", "files"], sorted(integ["issue_counts"].items())),
            "", f"Duplicate filenames: {integ['duplicate_filenames'] or 'none'}",
            f"Invalid metadata: {integ['invalid_metadata'] or 'none'}", "",
            "## Duplicates and overlaps (flagged for review, nothing deleted)", "",
            _table(["kind", "pairs"], list(s["duplicates"].items())),
            "", "## Annotation findings", "", _table(["finding", "count"], sorted(s["annotation_findings"].items())),
            "", "## Excluded recordings", "",
            _table(["recording", "reason"], [[e["recording_id"], e["reason"]] for e in s["excluded_recordings"]])
            if s["excluded_recordings"] else "None."]
    p = out / "DATASET_QUALITY.md"
    p.write_text("\n".join(q_md) + "\n", encoding="utf-8")
    paths.append(p)

    sp = s["splits"]
    rows = []
    for split, v in sp.items():
        for c, cv in v["classes"].items():
            rows.append([split, c, cv["units"], cv["event_seconds"]])
    l_md = ["# Splits and leakage verification", "",
            f"Independent recording groups: {s['n_groups']}", "",
            "## Split overview", "",
            _table(["split", "recordings", "groups", "hours", "sites", "negative-only recordings"],
                   [[k, v["recordings"], v["groups"], v["hours"], ", ".join(v["sites"]),
                     v.get("negative_only_recordings", 0)] for k, v in sp.items()]),
            "", "## Class units per split", "", _table(["split", "class", "label units", "event seconds"], rows),
            "", "## Notes", "", *([f"- {n}" for n in s["split_notes"]] or ["- none"]),
            "", "## Leakage checks", "",
            _table(["check", "result", "detail", "violations"],
                   [[c["name"], "PASS" if c["passed"] else "FAIL", c["detail"], len(c["violations"])]
                    for c in s["leakage_checks"]])]
    p = out / "SPLITS_AND_LEAKAGE.md"
    p.write_text("\n".join(l_md) + "\n", encoding="utf-8")
    paths.append(p)

    p = out / "STORAGE.md"
    p.write_text("# Storage after Phase 1 preparation\n\n```\n" + storage.format_table() + "\n```\n", encoding="utf-8")
    paths.append(p)
    return paths
