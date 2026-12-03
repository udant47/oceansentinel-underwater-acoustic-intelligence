"""Orcasound (s3://acoustic-sandbox, CC BY-NC-SA 4.0) acquisition and readers.

Four sub-collections are used, each with different label semantics:

* Pod.Cast SRKW detection sets: human-labelled call segments (positives only; the rest of each file
  is "no SRKW call annotated").
* Humpback recordings with Raven selection tables (Emily Vierling, 2021).
* Vessel passages (2017): recording-level labels from folder names, documented by photos/range.
* Sperm whale (2018): recording-level weak label from folder name; held out as a novel class.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oceansentinel.data.download import safe_extract, s3_list
from oceansentinel.data.manifest import Annotation, Recording
from oceansentinel.data.sources import SourceContext
from oceansentinel.data.sources.common import convert_to_flac, fill_audio_fields, parse_orcasound_name
from oceansentinel.data.taxonomy import Taxonomy
from oceansentinel.utils.logging import get_logger

log = get_logger(__name__)
TAXONOMY: Taxonomy | None = None   # set by the pipeline before reading
TYPO_ALIASES = frozenset({"c all", "ca ll", "cal'", "cll"})   # spelling fixes (vs. synonyms like SRKWs)
SITE_ALIASES: dict[str, str] = {}  # set by the pipeline before reading (source spelling -> site_id)


def _log_conversion(ctx: SourceContext, src: str, dest: Path, info: dict[str, Any]) -> None:
    ctx.raw_dir.mkdir(parents=True, exist_ok=True)
    with (ctx.raw_dir / "_conversions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"source": src, "dest": ctx.rel(dest), **info}) + "\n")


def _map(source: str, label: str, uncertain: frozenset[str] = frozenset()) -> tuple[str | None, str]:
    if TAXONOMY is None:
        raise RuntimeError("orcasound.TAXONOMY must be set before reading")
    return TAXONOMY.map(source, label, uncertain)


# --------------------------------------------------------------------------------------- Pod.Cast

def acquire_podcast(cfg: dict, ctx: SourceContext) -> None:
    assert ctx.downloader is not None
    for key in cfg["archives"]:
        name = Path(key).name.removesuffix(".tar.gz")
        out_dir = ctx.raw_dir / name
        if (out_dir / "_complete").exists():
            continue
        tar = ctx.downloader.fetch(f"{cfg['base_url']}/{key}", ctx.tmp_dir / Path(key).name, "orcasound_podcast")
        ex_dir = ctx.tmp_dir / f"{name}_extract"
        files = safe_extract(tar, ex_dir, (".wav", ".tsv", ".md", ".txt"))
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.suffix.lower() == ".wav":
                dest = out_dir / "audio" / (f.stem + ".flac")
                _log_conversion(ctx, f"{key}:{f.name}", dest, convert_to_flac(f, dest))
            else:
                shutil.copy2(f, out_dir / f.name)  # keep original annotation/README files untouched
        shutil.rmtree(ex_dir)        # temporary extraction created by this function
        tar.unlink()                 # temporary archive; every member is now verified in data/raw
        (out_dir / "_complete").write_text(key, encoding="utf-8")


def _podcast_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def read_podcast(cfg: dict, ctx: SourceContext) -> tuple[list[Recording], list[Annotation]]:
    recs: list[Recording] = []
    anns: list[Annotation] = []
    orig = cfg["original_label"]
    aliases = {k.lower(): v for k, v in (cfg.get("label_aliases") or {}).items()}
    aliases.setdefault(orig.lower(), orig)
    uncertain = frozenset(cfg.get("uncertain_labels") or [])
    for key in cfg["archives"]:
        name = Path(key).name.removesuffix(".tar.gz")
        d = ctx.raw_dir / name
        tsvs = sorted(d.glob("*.tsv"))
        if not tsvs:
            log.warning("Pod.Cast archive missing locally or has no TSV", extra={"archive": name})
            continue
        rows = [r for t in tsvs for r in _podcast_tsv(t)]
        by_file: dict[str, list[dict[str, str]]] = {}
        for r in rows:
            by_file.setdefault(Path(r["wav_filename"]).stem, []).append(r)
        for audio in sorted((d / "audio").glob("*.*")):
            stem = audio.stem
            rid = f"orcasound_podcast:{name}/{stem}"
            frows = by_file.get(stem, [])
            first = frows[0] if frows else {}
            dt = parse_orcasound_name(stem)
            rec = Recording(
                recording_id=rid, file_path=ctx.rel(audio), source_dataset="orcasound_podcast",
                original_filename=f"{stem}.wav", license=cfg["license"], source_url=f"{cfg['base_url']}/{key}",
                # Stream id: Round2 'data_source_id' and SVeirs 'date' are the same Unix stream id, so a
                # 30-min SVeirs master and the Round2 1-min chunks of that stream share a session.
                session_id=(first.get("data_source_id") or
                            (first.get("date", "") if first.get("date", "").isdigit() else "") or
                            first.get("master_wav") or stem.split("__")[0]),
                species=cfg["species"] if any(_dur(r) > 0.01 for r in frows) else "",
                site_id=SITE_ALIASES.get(first.get("location", ""), first.get("location", "")),
                recording_date=_any_date(first.get("date", "")),
                recording_start_time="",   # chunk offset inside the source stream is not published
                annotation_scope="srkw_call" if frows else "",
                metadata_provenance="site,date,session=source(tsv);start_time=unknown (stream start in "
                                    "filename, chunk offset not given);audio=measured",
                extra={"archive": name, "data_source": first.get("data_source", ""),
                       "stream_start_local": dt.isoformat() if dt else ""},
            )
            if not frows:
                rec.exclusion_reason = "audio file has no row in the archive TSV (annotation status unknown)"
            recs.append(fill_audio_fields(rec, audio))
            for i, r in enumerate(frows):
                dur = _dur(r)
                if dur <= 0.01:          # documented placeholder for negative-only files
                    continue
                start = float(r.get("start_time_s") or r.get("start"))
                raw = (r.get("label") or r.get("tag") or orig).strip() or orig
                base = normalize_tag(raw, aliases)
                mapped, why = _map("orcasound_podcast", base, uncertain)
                typo_fixed = raw.strip().lower() in TYPO_ALIASES
                conf = ("human_uncertain" if base in uncertain else
                        "human_verified_label_normalized" if typo_fixed else "human_verified")
                anns.append(Annotation(f"{rid}#{i:04d}", rid, raw, mapped, start, start + dur, conf,
                                       annotator=r.get("data_source", "") or name, exclusion_reason=why))
    return recs, anns


def _dur(r: dict[str, str]) -> float:
    try:
        return float(r.get("duration_s") or 0)
    except ValueError:
        return -1.0


def normalize_tag(raw: str, aliases: dict[str, str]) -> str:
    """Matching key for a free-text tag: trim, drop '(S10?)'-style call-type codes, lower-case, apply
    aliases (keys lower-case). Canonical names produced by aliases are returned unchanged."""
    t = re.sub(r"\s+", " ", re.sub(r"\s*\(.*?\)\s*", " ", raw)).strip()
    return aliases.get(t.lower(), t.lower())


def _any_date(s: str) -> str:
    """'9/27/2017', '2019-07-05' or a Unix timestamp -> 'YYYY-MM-DD' (UTC for timestamps); else ''."""
    s = (s or "").strip()
    if s.isdigit() and len(s) >= 9:
        return datetime.fromtimestamp(int(s), tz=timezone.utc).date().isoformat()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    try:
        m, d, y = (int(x) for x in s.split("/"))
        return f"{y:04d}-{m:02d}-{d:02d}"
    except ValueError:
        return ""


# --------------------------------------------------------------------------------------- humpback

def acquire_humpback(cfg: dict, ctx: SourceContext) -> None:
    assert ctx.downloader is not None
    for key, size in s3_list(cfg["base_url"], cfg["prefix"] + "/"):
        if key.endswith((".flac", ".txt")):
            sub = "annotations" if key.endswith(".txt") else "audio"
            ctx.downloader.fetch(f"{cfg['base_url']}/{key}", ctx.raw_dir / sub / Path(key).name,
                                 "orcasound_humpback", size)


def read_humpback(cfg: dict, ctx: SourceContext) -> tuple[list[Recording], list[Annotation]]:
    recs, anns = [], []
    uncertain = frozenset(cfg.get("uncertain_call_types", []))
    for audio in sorted((ctx.raw_dir / "audio").glob("*.flac")):
        stem = audio.stem
        rid = f"orcasound_humpback:{stem}"
        table = ctx.raw_dir / "annotations" / f"{stem}.Table.1.selections.txt"
        dt = parse_orcasound_name(stem)
        date = dt.date().isoformat() if dt else _yymmdd(stem)
        rec = Recording(
            recording_id=rid, file_path=ctx.rel(audio), source_dataset="orcasound_humpback",
            original_filename=audio.name, license=cfg["license"],
            source_url=f"{cfg['base_url']}/{cfg['prefix']}/flac_files/{audio.name}",
            session_id=f"{cfg['site_id']}:{date}", species=cfg["species"], site_id=cfg["site_id"],
            recording_date=date, recording_start_time=dt.isoformat() if dt else "",
            annotation_scope="humpback_call" if table.exists() else "",
            metadata_provenance="site=source(README data_node);date,start_time=derived(filename);audio=measured",
        )
        if not table.exists():
            rec.exclusion_reason = "no selection table"
        recs.append(fill_audio_fields(rec, audio))
        if not table.exists():
            continue
        with table.open(newline="", encoding="utf-8") as fh:
            for i, r in enumerate(csv.DictReader(fh, delimiter="\t")):
                label = (r.get("Call Type") or "").strip()
                mapped, why = _map("orcasound_humpback", label, uncertain)
                anns.append(Annotation(
                    f"{rid}#{i:04d}", rid, label, mapped, _f(r.get("Begin Time (s)")), _f(r.get("End Time (s)")),
                    "human_uncertain" if label in uncertain else "human_verified", annotator="Emily Vierling",
                    low_freq_hz=_f(r.get("Low Freq (Hz)")), high_freq_hz=_f(r.get("High Freq (Hz)")),
                    exclusion_reason=why))
    return recs, anns


def _yymmdd(stem: str) -> str:
    """'211026-133018-...' -> '2021-10-26' (filename convention, flagged as derived)."""
    head = stem.split("-")[0]
    if len(head) == 6 and head.isdigit():
        return f"20{head[:2]}-{head[2:4]}-{head[4:]}"
    return ""


def _f(v: str | None) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


# --------------------------------------------------------------------------------------- vessels

def acquire_vessels(cfg: dict, ctx: SourceContext) -> None:
    assert ctx.downloader is not None
    listing = s3_list(cfg["base_url"], cfg["prefix"] + "/")
    passages: dict[str, list[tuple[str, int]]] = {}
    for key, size in listing:
        parts = key.split("/")
        if len(parts) == 4 and key.endswith(".wav"):
            passages.setdefault(parts[2], []).append((key, size))
        elif len(parts) == 3 and key.endswith((".txt", ".theo", ".ods")):
            ctx.downloader.fetch(f"{cfg['base_url']}/{key}", ctx.raw_dir / "notes" / parts[2],
                                 "orcasound_vessels", size)
    for passage, wavs in sorted(passages.items()):
        wavs.sort()
        k = cfg.get("files_per_passage", 1)
        mid = len(wavs) // 2
        for key, size in wavs[max(0, mid - k // 2): max(0, mid - k // 2) + k]:
            dest = ctx.raw_dir / passage / (Path(key).stem + ".flac")
            if dest.exists():
                continue
            tmp = ctx.downloader.fetch(f"{cfg['base_url']}/{key}", ctx.tmp_dir / passage / Path(key).name,
                                       "orcasound_vessels", size)
            _log_conversion(ctx, key, dest, convert_to_flac(tmp, dest))


def read_vessels(cfg: dict, ctx: SourceContext) -> tuple[list[Recording], list[Annotation]]:
    recs, anns = [], []
    for audio in sorted(ctx.raw_dir.glob("*/*.flac")):
        passage = audio.parent.name
        label = "ship_passage" if passage.lower().startswith("ship") else "boat_passage"
        rid = f"orcasound_vessels:{passage}/{audio.stem}"
        dt = parse_orcasound_name(audio.stem)
        rec = Recording(
            recording_id=rid, file_path=ctx.rel(audio), source_dataset="orcasound_vessels",
            original_filename=audio.stem + ".wav", license=cfg["license"],
            source_url=f"{cfg['base_url']}/{cfg['prefix']}/{passage}/{audio.stem}.wav",
            session_id=f"vessel:{passage}", site_id=cfg["site_id"],
            recording_date=dt.date().isoformat() if dt else "", recording_start_time=dt.isoformat() if dt else "",
            annotation_scope="recording_level", recording_label=label,
            metadata_provenance="label=derived(folder name);site=assumed(collection documented at Orcasound Lab, "
                                "not stated per file);start_time=derived(filename, local time);audio=measured",
        )
        recs.append(fill_audio_fields(rec, audio))
        mapped, why = _map("orcasound_vessels", label)
        anns.append(Annotation(f"{rid}#rec", rid, label, mapped, None, None, "recording_level_weak",
                               annotator="Orcasound (Lauren)", exclusion_reason=why))
    return recs, anns


# --------------------------------------------------------------------------------------- sperm whale

def acquire_sperm(cfg: dict, ctx: SourceContext) -> None:
    assert ctx.downloader is not None
    for item in cfg["files"]:
        key = item["key"]
        dest = ctx.raw_dir / item["site_id"] / (Path(key).stem + ".flac")
        if dest.exists():
            continue
        tmp = ctx.downloader.fetch(f"{cfg['base_url']}/{key}", ctx.tmp_dir / Path(key).name, "orcasound_sperm_whale")
        _log_conversion(ctx, key, dest, convert_to_flac(tmp, dest))


def read_sperm(cfg: dict, ctx: SourceContext) -> tuple[list[Recording], list[Annotation]]:
    recs, anns = [], []
    label = "sperm_whale_present_recording_level"
    for item in cfg["files"]:
        key, site = item["key"], item["site_id"]
        audio = ctx.raw_dir / site / (Path(key).stem + ".flac")
        if not audio.exists():
            continue
        rid = f"orcasound_sperm_whale:{site}/{audio.stem}"
        dt = parse_orcasound_name(audio.stem)
        rec = Recording(
            recording_id=rid, file_path=ctx.rel(audio), source_dataset="orcasound_sperm_whale",
            original_filename=Path(key).name, license=cfg["license"], source_url=f"{cfg['base_url']}/{key}",
            session_id=f"sperm2018:{site}", species=cfg["species"], site_id=site,
            recording_date=dt.date().isoformat() if dt else ("2018-04-01" if audio.stem.startswith("LK_20180401")
                                                              else ""),
            recording_start_time=dt.isoformat() if dt else "",
            annotation_scope="recording_level", recording_label=label,
            metadata_provenance="label=derived(folder name, presence not verified per file);site=derived(folder);"
                                "date=derived(filename);audio=measured",
        )
        recs.append(fill_audio_fields(rec, audio))
        mapped, why = _map("orcasound_sperm_whale", label)
        anns.append(Annotation(f"{rid}#rec", rid, label, mapped, None, None, "recording_level_weak",
                               exclusion_reason=why))
    return recs, anns
