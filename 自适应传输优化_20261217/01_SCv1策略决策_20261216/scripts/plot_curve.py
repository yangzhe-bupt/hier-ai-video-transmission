"""Plot R_dec and conditional PSNR curves from loss_curve.json (matplotlib)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1] / "results" / "loss_curve.json"
d = json.loads(R.read_text(encoding="utf-8"))
res = d["results"]
arms = ["Arm0", "Arm1", "Arm2", "Arm3"]
colors = {"Arm0": "#888888", "Arm1": "#1f77b4", "Arm2": "#d62728", "Arm3": "#2ca02c"}
order = ["iid05", "iid10", "iid20", "ge10_b4", "ge20_b4"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, key, ylabel, title in [
    (axes[0], "R_dec", "decodable rate R_dec", "Base-layer decodability under loss"),
    (axes[1], "cond_psnr_mean", "conditional PSNR (dB)", "Quality on decodable GOPs"),
]:
    for arm in arms:
        xs, ys = [], []
        for i, sc in enumerate(order):
            row = next((r for r in res if r["scenario"] == sc and r["arm"] == arm), None)
            if row and row[key] is not None:
                xs.append(i); ys.append(row[key])
        ax.plot(xs, ys, marker="o", label=arm, color=colors[arm], linewidth=2)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=20)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(alpha=.3); ax.legend()
fig.suptitle(f"SCV1 controlled loss - {d['gops']} GOPs, {d['seeds']} seeds, videos={d['videos']}")
fig.tight_layout()
out = R.parent / "loss_curve.png"
fig.savefig(out, dpi=130)
print("wrote", out)
