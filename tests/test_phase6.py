"""Phase 6 tests: segmentation rules, unfamiliar segments, boundaries, IoU matching, metrics and integrity."""

from __future__ import annotations

import numpy as np
import pytest

from oceansentinel.events.matching import evaluate, iou, match, merge_into_bouts
from oceansentinel.events.segmentation import (LOW, NEG, POS, UNF, SegParams, event_confidence, flag_overlaps,
                                               segment_recording, unfamiliar_segments)


def seg(states, prm=SegParams(), starts=None, p=None, unf=None):
    n = len(states)
    starts = np.arange(n, dtype=float) if starts is None else np.asarray(starts, float)
    p = np.where(np.array(states) == POS, 0.9, 0.2) if p is None else p
    unf = np.full(n, 0.5) if unf is None else unf
    return segment_recording("r", starts, np.array(states, dtype=object), p, unf, prm)


def test_consecutive_positives_use_overlapping_timestamps():
    ev = seg([NEG, POS, POS, POS, NEG])
    assert len(ev) == 1 and (ev[0].raw_start_s, ev[0].raw_end_s) == (1.0, 8.0)   # 1 + 3 windows, not 3 x 5 s
    assert ev[0].stats["n_positive"] == 3


def test_low_confidence_bridges_only_up_to_limit():
    s = [POS, LOW, POS]
    assert len(seg(s, SegParams(max_lowconf_bridge=0, extend_with_lowconf_edges=False))) == 2
    assert len(seg(s, SegParams(max_lowconf_bridge=1))) == 1
    s2 = [POS, LOW, LOW, POS]
    assert len(seg(s2, SegParams(max_lowconf_bridge=1, extend_with_lowconf_edges=False))) == 2
    ev = seg(s2, SegParams(max_lowconf_bridge=2))
    assert len(ev) == 1 and ev[0].stats["n_bridged_gaps"] == 1 and ev[0].stats["n_low_confidence"] == 2


def test_low_confidence_never_starts_an_event():
    assert seg([LOW, LOW, LOW]) == []
    ev = seg([LOW, POS, LOW], SegParams(extend_with_lowconf_edges=True))
    assert len(ev) == 1 and (ev[0].raw_start_s, ev[0].raw_end_s) == (0.0, 7.0)


def test_negative_gaps():
    s = [POS, NEG, POS, NEG, NEG, POS]
    assert len(seg(s, SegParams(max_negative_gap=0))) == 3
    assert len(seg(s, SegParams(max_negative_gap=1))) == 2
    assert len(seg(s, SegParams(max_negative_gap=2))) == 1


def test_unfamiliar_windows_always_break_events_and_are_tracked():
    s = [POS, UNF, POS]
    unf = np.array([0.5, 0.9, 0.5])
    assert len(seg(s, SegParams(max_lowconf_bridge=5, max_negative_gap=5), unf=unf)) == 2
    sg = unfamiliar_segments("r", np.arange(6.0), np.array([UNF, UNF, NEG, UNF, POS, UNF], dtype=object),
                             np.array([0.7, 0.8, 0.1, 0.9, 0.2, 0.65]))
    assert [(x.start_s, x.end_s, x.n_windows) for x in sg] == [(0.0, 6.0, 2), (3.0, 8.0, 1), (5.0, 10.0, 1)]
    assert sg[0].unf_max == 0.8 and sg[0].unf_mean == pytest.approx(0.75)
    ev = seg([POS, POS, NEG, NEG, NEG, NEG])
    flag_overlaps(ev, sg)
    assert ev[0].stats["overlaps_unfamiliar"] is True and sg[0].overlaps_event


def test_min_positive_duration_and_shrink():
    s = [NEG, POS, NEG, NEG, POS, POS, POS, NEG]
    ev = seg(s, SegParams(min_positive_windows=2))
    assert len(ev) == 1 and ev[0].raw_start_s == 4.0
    ev = seg(s, SegParams(boundary_shrink_s=2.0, min_positive_windows=2))
    assert (ev[0].start_s, ev[0].end_s) == (6.0, 9.0)           # window-centre frames 4+2 .. 6+5-2
    one = seg([POS], SegParams(boundary_shrink_s=2.5))
    assert (one[0].start_s, one[0].end_s) == (2.0, 3.0)          # collapsed run -> 1 s at the centre
    assert seg(s, SegParams(min_duration_s=7.5)) == [] or all(e.duration_s >= 7.5 for e in seg(s, SegParams(min_duration_s=7.5)))


def test_event_confidence_and_stats():
    ev = seg([POS, LOW, POS], SegParams(max_lowconf_bridge=1), p=np.array([0.9, 0.6, 0.8]))
    st = ev[0].stats
    assert st["p_max"] == 0.9 and st["p_min"] == 0.6 and st["frac_positive"] == pytest.approx(2 / 3)
    assert st["event_confidence"] == pytest.approx(event_confidence(st)) == pytest.approx(np.mean([0.9, 0.6, 0.8]) * 2 / 3)


def test_timestamp_ordering_and_duplicates_rejected():
    with pytest.raises(ValueError):
        seg([POS, POS], starts=[1.0, 1.0])
    with pytest.raises(ValueError):
        seg([POS, POS], starts=[2.0, 1.0])


def test_missing_windows_and_end_aligned_last_window():
    ev = seg([POS, POS, POS], starts=[0.0, 1.0, 56.25])        # gap in timestamps is respected
    assert ev[0].raw_end_s == 61.25
    assert seg([]) == []


def test_iou_and_bouts():
    assert iou((0, 2), (1, 3)) == pytest.approx(1 / 3)
    assert iou((0, 1), (2, 3)) == 0.0
    assert merge_into_bouts([(0, 1), (2.5, 3), (3.5, 4), (10, 11)], 2.0) == [(0, 4), (10, 11)]
    assert merge_into_bouts([], 2.0) == []


def test_one_to_one_matching():
    pred = [(0, 2), (0.1, 2.1), (10, 12)]
    gt = [(0, 2), (10.5, 12.5)]
    m = match(pred, gt, 0.3)
    assert len(m) == 2 and len({j for _, j, _ in m}) == 2 and len({i for i, _, _ in m}) == 2
    assert match([], gt, 0.1) == [] and match(pred, [], 0.1) == []


def test_evaluate_counts_metrics_and_ignore_regions():
    pred = {"a": [(0, 2), (5, 7), (20, 22)], "b": []}
    gt = {"a": [(0.5, 2.5), (30, 31)], "b": [(1, 2)]}
    ign = {"a": [(19, 23)]}
    r = evaluate(pred, gt, {"a": 0.5, "b": 0.5}, 0.3, ign)
    assert (r["tp"], r["fp"], r["fn"], r["ignored_on_uncertain"]) == (1, 1, 2, 1)
    assert r["precision"] == 0.5 and r["recall"] == pytest.approx(1 / 3)
    assert r["fp_per_hour"] == 1.0 and r["onset_error_mean_s"] == -0.5 and r["offset_error_mean_s"] == -0.5
    assert r["per_recording"]["b"]["recall"] == 0.0
    empty = evaluate({}, {"a": []}, {"a": 1.0}, 0.3)
    assert empty["tp"] == empty["fp"] == empty["fn"] == 0 and empty["f1"] == 0.0


def test_recording_isolation():
    a = segment_recording("a", np.arange(3.0), np.array([POS] * 3, dtype=object), np.ones(3), np.zeros(3), SegParams())
    b = segment_recording("b", np.arange(3.0), np.array([POS] * 3, dtype=object), np.ones(3), np.zeros(3), SegParams())
    assert a[0].recording_id == "a" and b[0].recording_id == "b"          # events never span recordings
    r = evaluate({"a": [(0, 7)]}, {"b": [(0, 7)]}, {"a": 1.0, "b": 1.0}, 0.1)
    assert r["tp"] == 0 and r["fp"] == 1 and r["fn"] == 1


def test_reproducibility():
    rng = np.random.default_rng(0)
    states = rng.choice([POS, NEG, LOW, UNF], size=200, p=[0.3, 0.5, 0.15, 0.05]).astype(object)
    p = rng.random(200)
    u = rng.random(200)
    a = segment_recording("r", np.arange(200.0), states, p, u, SegParams(2, 1, 1, 2.0, 2.0))
    b = segment_recording("r", np.arange(200.0), states, p, u, SegParams(2, 1, 1, 2.0, 2.0))
    assert [e.to_row() for e in a] == [e.to_row() for e in b]


def test_frozen_config_hash_detects_change(tmp_path):
    import hashlib
    import json
    cfg = {"segmentation": SegParams().__dict__, "matching": {"primary_iou": 0.3}}
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    cfg["matching"]["primary_iou"] = 0.5
    assert hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() != h
