import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]  # neurocomputing_extension/
L = pd.read_csv(BASE / "outputs" / "ext_layer_profile.csv")
L = L[L.layer > 0]  # skip embedding layer
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
cols = {"0.5b": "#9ecae1", "1.5b": "#6baed6", "3b": "#3182bd", "7b": "#08519c"}
for s, c in cols.items():
    g = L[L.model == f"qwen2.5-{s}-instruct"].groupby("rel_depth")[["drift_flip", "drift_noflip"]].mean()
    ax[0].plot(g.index, g.drift_flip, color=c, lw=1.8, label=f"{s.upper()} flip")
    ax[0].plot(g.index, g.drift_noflip, color=c, lw=1.2, ls="--")
    ax[1].plot(g.index, g.drift_flip / g.drift_noflip, color=c, lw=1.8, label=s.upper())
ax[0].set_xlabel("Relative layer depth"); ax[0].set_ylabel("Mean cosine drift")
ax[0].set_title("Drift at scoring position\n(solid: flipped, dashed: not flipped)", fontsize=9)
ax[1].axhline(1, color="grey", lw=0.8)
ax[1].set_xlabel("Relative layer depth"); ax[1].set_ylabel("Flipped / not flipped")
ax[1].set_title("Ratio of mean drift", fontsize=9); ax[1].legend(title="Qwen2.5 Instruct", fontsize=8, title_fontsize=8, frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(BASE / "outputs" / "fig15_layer_drift.pdf")
