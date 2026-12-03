"""Record-level explanations for the open-set policy (Phase 5), the anomaly detector (Phase 7) and the event
segmentation (Phase 6). Everything is recomputed from the frozen components; nothing is re-tuned."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from oceansentinel.events.matching import iou, match
from oceansentinel.events.segmentation import LOW, NEG, POS, UNF, SegParams, segment_recording

# ----------------------------------------------------------------------------- open-set (Phase 5)


def openset_record(p: float, logit: float, unf: float, policy: Mapping[str, float], temperature: float) -> dict[str, Any]:
    """Why a window got its state. Rules are applied in the Phase 5 order: unfamiliar, then low-confidence,
    then the 0.5 decision. Max-probability and energy are reported for context only (Phase 5 showed they rank
    'SRKW-ness', not unfamiliarity, for this binary head, and they are not used by the policy)."""
    if not all(np.isfinite([p, logit, unf])):
        raise ValueError("non-finite open-set inputs")
    thr_u, w, d = policy["unfamiliar_threshold"], policy["low_conf_halfwidth"], policy["decision_threshold"]
    if unf >= thr_u:
        state, rule = "potentially_unfamiliar", f"kNN-1 cosine distance {unf:.3f} >= {thr_u:.3f} (rule 1)"
    elif abs(p - d) <= w:
        state, rule = "low_confidence", f"|p - {d}| = {abs(p - d):.3f} <= {w:.3f} (rule 2)"
    else:
        state = "known_positive" if p >= d else "known_negative"
        rule = f"p = {p:.3f} {'>=' if p >= d else '<'} {d} outside the low-confidence band (rule 3)"
    z = logit / temperature
    return {"state": state, "rule": rule, "unfamiliarity_margin": unf - thr_u, "confidence_margin": abs(p - d) - w,
            "max_prob_uncertainty": 1.0 - max(p, 1.0 - p), "energy": float(-temperature * np.logaddexp(0.0, z))}


# ----------------------------------------------------------------------------- anomaly (Phase 7 kNN)


def knn_neighbours(det, X: np.ndarray, k: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Indices and distances of the k nearest reference rows for the Phase 7 ``KNNAnomaly`` (same metric and
    preprocessing as its score; the k-th distance equals the anomaly score for agg='kth')."""
    Q = det._prep(det._check_fitted(X))
    idx = np.empty((len(Q), k), int)
    dist = np.empty((len(Q), k))
    for a in range(0, len(Q), chunk):
        d = det._dist(Q[a:a + chunk])
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        dd = np.take_along_axis(d, part, 1)
        o = np.argsort(dd, 1)
        idx[a:a + chunk], dist[a:a + chunk] = np.take_along_axis(part, o, 1), np.take_along_axis(dd, o, 1)
    return idx, dist


def anomaly_reason(query: Mapping[str, Any], neigh: Sequence[Mapping[str, Any]], threshold: float, score: float,
                   ref_conditions: set[str], ref_sites: set[str], level_db: float = 6.0) -> dict[str, Any]:
    """Rule-based, documented attribution of a high kNN distance to its most likely *kind* of cause.
    It never names a species; 'acoustic content' means the window differs from the nearest background windows
    in content that the embedding encodes, which may be biological, anthropogenic or environmental."""
    recs = [n["recording_id"] for n in neigh]
    top_rec, top_n = max(((r, recs.count(r)) for r in set(recs)), key=lambda t: t[1])
    rms_n = [n["rms_dbfs"] for n in neigh if n.get("rms_dbfs") is not None]
    d_level = (query["rms_dbfs"] - float(np.median(rms_n))) if (query.get("rms_dbfs") is not None and rms_n) else None
    if score < threshold:
        kind = "not anomalous"
    elif query["condition"] not in ref_conditions:
        kind = "recording-condition difference (recording chain absent from the baseline)"
    elif query["site_id"] not in ref_sites:
        kind = "site difference (site absent from the baseline)"
    elif d_level is not None and abs(d_level) >= level_db:
        kind = f"level difference ({d_level:+.1f} dB vs neighbours) plus content"
    else:
        kind = "acoustic content differs from the nearest background windows"
    return {"score": score, "threshold": threshold, "exceeds": score >= threshold, "likely_driver": kind,
            "neighbour_top_recording": top_rec, "neighbour_top_recording_share": top_n / len(recs),
            "neighbour_recordings": len(set(recs)), "level_diff_db_vs_neighbours": d_level,
            "neighbour_same_condition_share": float(np.mean([n["condition"] == query["condition"] for n in neigh]))}


# ----------------------------------------------------------------------------- events (Phase 6)


def _bounds_reason(states: np.ndarray, a: int, b: int) -> dict[str, str]:
    def why(i, side):
        if i < 0 or i >= len(states):
            return "recording boundary"
        return {NEG: "known_negative window", UNF: "potentially_unfamiliar window (always breaks events)",
                LOW: "low_confidence window not bridged", POS: "adjacent positive run of a separate event (low-confidence gap not bridged)"}[states[i]]
    return {"start_window_state": str(states[a]), "end_window_state": str(states[b]),
            "start_stopped_by": why(a - 1, "start"), "end_stopped_by": why(b + 1, "end")}


def explain_recording_events(rid: str, starts: np.ndarray, states: np.ndarray, p: np.ndarray, unf: np.ndarray,
                             prm: SegParams, bouts: Sequence[tuple[float, float]] | None, iou_thr: float = 0.3) -> dict[str, Any]:
    """Event records (with the windows that set each boundary) and diagnoses of errors and missed bouts.
    ``bouts`` is None for recordings without SRKW annotations (non-target recordings)."""
    events = segment_recording(rid, starts, states, p, unf, prm)
    loose = segment_recording(rid, starts, states, p, unf, SegParams(**{**prm.__dict__, "min_positive_windows": 1}))
    kept = {(e.raw_start_s, e.raw_end_s) for e in events}
    dropped = [e for e in loose if not any(e.raw_start_s >= s - 1e-9 and e.raw_end_s <= t + 1e-9 for s, t in kept)]
    pred = [(e.start_s, e.end_s) for e in events]
    m = match(pred, list(bouts), iou_thr) if bouts else []
    matched_pred = {i: (j, v) for i, j, v in m}
    matched_gt = {j for _, j, _ in m}
    recs = []
    for i, e in enumerate(events):
        a, b = e.window_idx[0], e.window_idx[-1]
        ov = [j for j, g in enumerate(bouts or []) if min(e.end_s, g[1]) - max(e.start_s, g[0]) > 0]
        if bouts is None:
            diag = "non-target recording (no SRKW annotation scope)"
        elif i in matched_pred:
            diag = "correct (matched)"
        elif len(ov) >= 2:
            diag = "merged separate bouts"
        elif len(ov) == 1 and ov[0] in matched_gt:
            diag = "fragment (bout already matched by another event)"
        elif len(ov) == 1:
            best = iou((e.start_s, e.end_s), bouts[ov[0]])
            diag = f"boundary error (IoU {best:.2f} < {iou_thr})"
        else:
            diag = "false positive (no annotated SRKW call)"
        pos_idx = [k for k in e.window_idx if states[k] == POS]
        recs.append({"recording_id": rid, "event_index": i, "start_s": e.start_s, "end_s": e.end_s, "raw_start_s": e.raw_start_s,
                     "raw_end_s": e.raw_end_s, "first_window_start_s": float(starts[a]), "last_window_start_s": float(starts[b]),
                     "n_windows": len(e.window_idx), "n_positive": e.stats["n_positive"], "n_low_confidence_edges": e.stats["n_low_confidence"],
                     "first_positive_start_s": float(starts[pos_idx[0]]), "last_positive_start_s": float(starts[pos_idx[-1]]),
                     "p_mean": e.stats["p_mean"], "unf_max": e.stats["unf_max"], "event_confidence": e.stats["event_confidence"],
                     "overlapping_bouts": len(ov), "matched_iou": matched_pred.get(i, (None, None))[1], "diagnosis": diag,
                     **_bounds_reason(states, a, b)})
    missed = []
    for j, g in enumerate(bouts or []):
        if j in matched_gt:
            continue
        cover = np.where((starts < g[1]) & (starts + prm.window_s > g[0]))[0]
        st = states[cover]
        ov_ev = [i for i, e in enumerate(events) if min(e.end_s, g[1]) - max(e.start_s, g[0]) > 0]
        if len(ov_ev) >= 2:
            gap_states = {str(states[k]) for k in range(events[ov_ev[0]].window_idx[-1] + 1, events[ov_ev[1]].window_idx[0])}
            cause = "split into several events" + (" by an unfamiliar window" if UNF in gap_states else "")
        elif len(ov_ev) == 1:
            cause = "covered by an event that did not reach IoU (merged or boundary error)"
        elif any(d for d in dropped if min(d.raw_end_s, g[1]) - max(d.raw_start_s, g[0]) > 0):
            cause = "positive run shorter than min_positive_windows (dropped)"
        elif (st == UNF).any() and float(p[cover].max(initial=0)) >= 0.5:
            cause = "classifier positive but rejected as potentially_unfamiliar"
        elif (st == LOW).any() and not (st == POS).any():
            cause = "only low_confidence windows (cannot start an event)"
        else:
            cause = "classifier below threshold (max p < 0.5)" if float(p[cover].max(initial=0)) < 0.5 else "other"
        missed.append({"recording_id": rid, "bout_start_s": g[0], "bout_end_s": g[1], "cause": cause,
                       "max_p": float(p[cover].max(initial=0)), "max_unf": float(unf[cover].max(initial=0)),
                       "window_states": {str(k): int(v) for k, v in zip(*np.unique(st.astype(str), return_counts=True))} if len(st) else {}})
    return {"events": recs, "missed_bouts": missed, "dropped_short_runs": len(dropped)}
