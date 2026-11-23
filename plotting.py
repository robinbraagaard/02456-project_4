import os
import json
import glob
import matplotlib.pyplot as plt

results = {}

for path in glob.glob("outputs/results/*.json"):
    dataset, method, k = os.path.basename(path)[:-5].rsplit("_", 2)
    with open(path, "r") as f:
        results.setdefault((dataset, method), {})[int(k[1:])] = json.load(f)

fig, axes = plt.subplots(1, 3, figsize = (12, 4))

for ax, metric in zip(axes, ["precision", "recall", "mrr"]):
    for (dataset, method), scores_by_k in sorted(results.items()):
        ks = sorted(scores_by_k.keys())
        ax.plot(ks, [scores_by_k[k]["test"][metric] for k in ks], marker = "o", label = f"{method} ({dataset})")
    ax.set_xlabel("k")
    ax.set_ylabel(metric)
axes[0].legend()
fig.tight_layout()
fig.savefig("outputs/results/metrics_by_k.png", dpi = 150)