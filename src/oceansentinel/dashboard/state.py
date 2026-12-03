"""Cached access to project artefacts and heavy objects (one load per Streamlit server process)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from oceansentinel.dashboard import data as D
from oceansentinel.dashboard.paths import Paths


@st.cache_resource(show_spinner=False)
def paths() -> Paths:
    P = Paths()
    P.ensure_writable()
    return P


@st.cache_data(show_spinner="Loading recording manifest...")
def recordings() -> pd.DataFrame:
    return D.load_recordings(paths())


@st.cache_data(show_spinner=False)
def annotations() -> pd.DataFrame:
    return D.load_annotations(paths())


@st.cache_data(show_spinner="Loading window predictions and anomaly scores...")
def windows() -> pd.DataFrame:
    return D.load_windows(paths())


@st.cache_data(show_spinner="Loading events...")
def events() -> pd.DataFrame:
    return D.load_events(paths(), windows(), annotations())


@st.cache_data(show_spinner=False)
def metrics() -> pd.DataFrame:
    return D.load_metrics(paths())


@st.cache_data(show_spinner=False)
def json_file(name: str) -> dict:
    return D.read_json(getattr(paths(), name), name)


@st.cache_data(show_spinner=False)
def xai_examples() -> pd.DataFrame:
    return D.load_xai_examples(paths())


@st.cache_data(show_spinner=False, max_entries=32)
def xai_arrays(example_id: str) -> dict[str, np.ndarray]:
    return D.load_xai_arrays(paths(), example_id)


@st.cache_data(show_spinner=False)
def channel_stats():
    from oceansentinel.embed.extract import channel_stats_from_phase2
    return channel_stats_from_phase2(paths().preprocessed)


def has_audio(recording_id: str) -> bool:
    """True if the recording's audio file is present (the public demo ships only a curated subset)."""
    try:
        return (paths().root / rec_row(recording_id)["file_path"]).exists()
    except (KeyError, IndexError, TypeError):
        return False


class AudioNotPublished(FileNotFoundError):
    """The recording exists in the manifest but its audio is not in this installation (e.g. the public demo)."""


@st.cache_data(show_spinner=False, max_entries=6)   # <= 6 x 120 s; a 250 kHz segment is ~120 MB (Phase 10 review)
def segment(file_path: str, start_s: float, end_s: float, channel_method: str, recording_id: str):
    """Only the requested span is read (bounded cache; never whole recordings)."""
    from oceansentinel.dashboard.audio import read_segment
    f = paths().root / file_path
    if not f.exists():
        # No absolute path in the message: the public cloud demo ships only a small curated audio subset.
        raise AudioNotPublished(f"the audio for {recording_id} is not in this installation (the public cloud demo includes only a "
                                "small curated set of recordings; the full dataset needs a local installation, see the README)")
    return read_segment(f, start_s, end_s, channel_method, channel_stats().get(recording_id))


@st.cache_resource(show_spinner="Loading the frozen Perch head, open-set policy and anomaly reference...")
def pipeline():
    from oceansentinel.dashboard.services import FrozenPipeline
    return FrozenPipeline(paths())


@st.cache_resource(show_spinner=False)
def bridge():
    from oceansentinel.dashboard.services import TFBridge
    return TFBridge(paths())


def safe(fn, *a, **k):
    """Call a loader; on DataUnavailable show a readable error and return None."""
    try:
        return fn(*a, **k)
    except D.DataUnavailable as ex:
        st.error(f"Not available: {ex}")
        return None


def rec_row(rid: str) -> pd.Series:
    r = recordings()
    return r[r["recording_id"] == rid].iloc[0]


def short(rid: str, n: int = 46) -> str:
    return rid if len(rid) <= n else rid.split(":")[0] + ":…" + rid[-(n - len(rid.split(":")[0]) - 2):]
