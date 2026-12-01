import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt


colors = {("fiqa", "bm25"): "tab:blue",
          ("fiqa", "dpr"): "tab:orange",
          ("fiqa", "pretrained-dpr-bert"): "tab:green",
          ("fiqa", "tf-idf"): "tab:red",
          ("squad", "bm25"): "tab:purple",
          ("squad", "dpr"): "tab:brown",
          ("squad", "pretrained-dpr-bert"): "tab:pink",
          ("squad", "tf-idf"): "tab:gray"}

# Plotting of retrieval metrics
results = {}

for path in glob.glob("outputs/results/*.json"):
    dataset, method, k = os.path.basename(path)[:-5].rsplit("_", 2)
    with open(path, "r") as f:
        results.setdefault((dataset, method), {})[int(k[1:])] = json.load(f)

fig, axes = plt.subplots(1, 3, figsize = (12, 4))

for ax, metric in zip(axes, ["precision", "recall", "mrr"]):
    for (dataset, method), scores_by_k in sorted(results.items()):
        ks = sorted(scores_by_k.keys())
        ax.plot(ks, [scores_by_k[k]["test"][metric] for k in ks], marker = "o", label = f"{method} ({dataset})", color = colors[(dataset, method)])
    ax.set_xlabel("k")
    ax.set_ylabel(metric)
axes[0].legend()
fig.tight_layout()
fig.savefig("outputs/results/metrics_by_k.png", dpi = 150)


# Plotting of train and val loss curves
titles = {"fiqa": "FiQA", "squad": "SQuAD"}
labels = {"dpr": "DPR (Scratch)", "pretrained-dpr-bert": "DPR (BERT)"}
folders = {"dpr": "", "pretrained-dpr-bert": "/bert"}

fig, axes = plt.subplots(1,2, figsize = (10, 4.6), sharey = True)

for ax, dataset in zip(axes, ["fiqa", "squad"]):
    for method in ["dpr", "pretrained-dpr-bert"]:
        with open(f"outputs/checkpoints/{dataset}{folders[method]}/losses.json", "r") as f:
            losses = json.load(f)
        steps = (np.arange(len(losses["train"]), dtype = int) + 1) * 500
        color = colors[(dataset, method)]
        ax.plot(steps, losses["val"], color = color, marker = "o", linewidth = 2, label = f"{labels[method]} validation")
        ax.plot(steps, losses["train"], color = color, linestyle = "--", linewidth = 2, label = f"{labels[method]} training")
        ax.set_title(titles[dataset])
        ax.set_xlabel("training step")
        ax.legend(fontsize = 8, loc = "upper center", bbox_to_anchor = (0.5, -0.17), ncol = 2, frameon = False)

axes[0].set_ylabel("DPR loss")
fig.tight_layout()
fig.savefig("outputs/results/loss_curves.png", dpi = 150, bbox_inches = "tight")

