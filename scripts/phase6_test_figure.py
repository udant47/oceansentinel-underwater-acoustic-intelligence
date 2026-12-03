"""Phase 6 val-vs-test summary figure (reads phase6_results.json only; no recomputation)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
R = json.loads((root / "outputs/reports/phase6/phase6_results.json").read_text())
val, test = R["grid"]["chosen"], R["final_test"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ths = ["0.1", "0.3", "0.5"]
x = np.arange(3)
for k, (name, d) in enumerate([("validation", val), ("test", test)]):
    ax[0].bar(x + (k - 0.5) * 0.38, [d["bouts"][t]["f1"] for t in ths], 0.38, label=name)
ax[0].set_xticks(x, [f"IoU {t}" for t in ths]); ax[0].set_ylabel("bout-level F1"); ax[0].set_ylim(0, 1)
ax[0].set_title("Event F1 (GT = bouts, gap 2 s)"); ax[0].legend()
tb = test["bouts"]["0.3"]
ax[1].hist(test["_onset"] if "_onset" in test else [], bins=20, alpha=.6, label="onset")
ax[1].hist(test["_offset"] if "_offset" in test else [], bins=20, alpha=.6, label="offset")
ax[1].axvline(0, color="k", lw=.8); ax[1].set_xlabel("predicted - annotated (s)"); ax[1].legend()
ax[1].set_title(f"Test boundary errors, matched at IoU 0.3 (n={tb['tp']})")
ax[2].hist(test.get("_iou", []), bins=15, range=(0.3, 1), color="tab:green")
ax[2].set_xlabel("IoU of matched pairs"); ax[2].set_title(f"Test IoU (mean {tb['mean_iou']:.2f})")
fig.tight_layout()
out = root / "outputs/phase6/figures/test_summary.png"
fig.savefig(out, dpi=120)
print(out)
