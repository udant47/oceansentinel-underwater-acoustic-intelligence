"""Print a compact summary of outputs/reports/phase4a/phase4a_results.json (for inspection)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    r = json.loads((root / "outputs/reports/phase4a/phase4a_results.json").read_text(encoding="utf-8"))
    for bb, t in r["baselines"].items():
        for task, res in t.items():
            sel, v = res["selected"], res["val"]
            cvci = res.get("selected_cv_ci", {})
            print(f"{bb:12s} {task:17s} {sel['model']:10s} {sel['params']} thr={sel['threshold']:.2f} "
                  f"cv_possible={sel['cv_possible']} cvF1CI={cvci.get('macro_f1', {}).get('ci95')} "
                  f"cvAPCI={cvci.get('pr_auc', {}).get('ci95')}")
            print(f"{'':30s} VAL F1={v['macro_f1']:.3f} AP={v.get('pr_auc', float('nan')):.3f} "
                  f"ROC={v.get('roc_auc', float('nan')):.3f} bal={v['balanced_accuracy']:.3f} ece={v.get('ece')} "
                  f"@0.5={v['at_0.5']:.3f} cm={v['confusion']} F1CI={res['val_ci']['macro_f1'].get('ci95')} "
                  f"APCI={res['val_ci']['pr_auc'].get('ci95')} val_groups={res['val_groups_by_class']}")
            fold_thr = [c.get("cv_fold_best_thresholds") for c in res["candidates"]
                        if c.get("cv") and c["model"] == sel["model"] and c["params"] == sel["params"]]
            if fold_thr:
                print(f"{'':30s} per-fold best thresholds: {fold_thr[0]}")
    print(json.dumps(r["comparisons"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
