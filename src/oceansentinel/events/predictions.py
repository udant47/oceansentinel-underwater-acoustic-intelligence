"""Window-level predictions with the frozen Phase 4B classifier and Phase 5 open-set policy.

Nothing is refitted on validation or test data: the classifier is loaded from its joblib file, the
temperature and thresholds from the Phase 5 policy file, and the kNN reference set is rebuilt from the
*training* Pod.Cast windows exactly as in Phase 5 (deterministic).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np

from oceansentinel.embed.store import EmbeddingStore
from oceansentinel.openset.scores import KNNDistance
from oceansentinel.train import optimize as O
from oceansentinel.train.data import load_dev

COLUMNS = ["recording_id", "window_id", "split", "group_id", "source_dataset", "start_s", "end_s", "p_srkw",
           "predicted_class", "unfamiliarity", "state"]


class FrozenPredictor:
    def __init__(self, root: Path, train_emb_dir: Path, tcfg: Mapping[str, Any], days: Mapping[str, str]) -> None:
        sel = joblib.load(root / "outputs/models/phase4b/perch_srkw_selected.joblib")
        pol = joblib.load(root / "outputs/models/phase5/openset_policy.joblib")
        self.model, self.policy, self.temperature = sel["model"], pol["policy"], float(pol["temperature"])
        if pol["method"][0] != "knn":
            raise ValueError("Phase 5 policy method changed; expected kNN")
        d = load_dev(train_emb_dir, ("train",))
        D = O.srkw_data(d, "embedding", tcfg, days)
        tr = D.subset(~D.partial)
        self.knn = KNNDistance(**pol["method"][1]).fit(tr.X)
        self.n_reference = len(tr.X)

    def p_srkw(self, X: np.ndarray) -> np.ndarray:
        lg = self.model.logit(X)
        return 1.0 / (1.0 + np.exp(-lg / self.temperature))

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        p = self.p_srkw(X)
        u = self.knn.score(X)
        return {"p_srkw": p, "unfamiliarity": u, "state": self.policy.assign(p, u),
                "predicted_class": np.where(p >= self.policy.decision_threshold, "srkw", "no_srkw")}


def predict_store(pred: FrozenPredictor, path: Path) -> list[dict[str, Any]]:
    with EmbeddingStore(path, "r") as st:
        b = st.read()
    out = pred.predict(b.embeddings.astype(np.float32))
    rows = []
    for i in range(len(b.recording_id)):
        rows.append({"recording_id": b.recording_id[i], "window_id": b.meta["window_id"][i], "split": b.meta["split"][i],
                     "group_id": b.meta["group_id"][i], "source_dataset": b.meta["source_dataset"][i],
                     "start_s": float(b.start_s[i]), "end_s": float(b.end_s[i]), "p_srkw": float(out["p_srkw"][i]),
                     "predicted_class": out["predicted_class"][i], "unfamiliarity": float(out["unfamiliarity"][i]),
                     "state": out["state"][i]})
    return rows
