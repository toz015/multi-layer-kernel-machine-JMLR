"""Re-render MSD (10% subset) figures from saved CSVs with larger fonts.

Reproduces fig1-fig4 from comparison_table.csv and fig5 from
d_sensitivity_table.csv. The training-curve plots (training_curves.png,
fig6_d_training_curves.png) and the conformal scatter (fig4_conformal_MSD.png)
are NOT regenerated because the per-epoch / per-test-point arrays were not
persisted to CSV; see replots/README.txt.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "replots")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "figure.titlesize": 24,
})
ANNOT_FS = 13

df = pd.read_csv(os.path.join(HERE, "comparison_table.csv")).set_index("Method")
methods = df.index.tolist()
colors = ["#e74c3c", "#3498db", "#9b59b6", "#f39c12", "#1abc9c", "#2ecc71", "#e91e63"]
x = np.arange(len(methods))
bar_w = 0.55

# Fig 1: Test MSE + Train MSE
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, col, title in [
    (axes[0], "Test MSE", "Test MSE by Method"),
    (axes[1], "Train MSE", "Train MSE by Method"),
]:
    vals = df[col].values
    bars = ax.bar(x, vals, width=bar_w, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right")
    ax.set_ylabel(col)
    ax.set_title(title, fontweight="bold")
    ax.set_yscale("log")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                f"{v:.2f}", ha="center", va="bottom", fontsize=ANNOT_FS)
    ax.grid(axis="y", alpha=0.3)
plt.suptitle("MSD (10% subset) — MSE Comparison (lower is better)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig1_mse_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()

# Fig 2: Runtime + CPU Peak Memory
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, col, title, logy in [
    (axes[0], "Time (s)", "Runtime (seconds)", True),
    (axes[1], "CPU Peak (MB)", "CPU Peak Memory (MB)", False),
]:
    vals = df[col].values
    bars = ax.bar(x, vals, width=bar_w, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right")
    ax.set_ylabel(col)
    ax.set_title(title, fontweight="bold")
    if logy:
        ax.set_yscale("log")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.03,
                f"{v:.1f}", ha="center", va="bottom", fontsize=ANNOT_FS)
    ax.grid(axis="y", alpha=0.3)
plt.suptitle("MSD (10% subset) — Efficiency Comparison", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_efficiency.png"), dpi=150, bbox_inches="tight")
plt.close()

# Fig 3: Scatter — Test MSE vs Runtime
fig, ax = plt.subplots(figsize=(10, 8))
for i, m in enumerate(methods):
    ax.scatter(df.loc[m, "Time (s)"], df.loc[m, "Test MSE"],
               color=colors[i], s=180, zorder=5, label=m)
    ax.annotate(m, (df.loc[m, "Time (s)"], df.loc[m, "Test MSE"]),
                textcoords="offset points", xytext=(8, 5), fontsize=14)
ax.set_xlabel("Runtime (s)")
ax.set_ylabel("Test MSE")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title("Test MSE vs Runtime  (lower-left is better)", fontweight="bold")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_mse_vs_time.png"), dpi=150, bbox_inches="tight")
plt.close()

# Fig 4: Conformal interval/coverage
cf = df[["Conf. Coverage", "Conf. Interval"]].dropna()
cf_methods = cf.index.tolist()
cf_colors = [colors[methods.index(m)] for m in cf_methods]
xc = np.arange(len(cf_methods))

fig, axes = plt.subplots(1, 2, figsize=(15, 7))
axes[0].bar(xc, cf["Conf. Interval"].values, width=bar_w,
            color=cf_colors, edgecolor="white", linewidth=0.8)
for v, xi in zip(cf["Conf. Interval"].values, xc):
    axes[0].text(xi, v + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=ANNOT_FS)
axes[0].set_xticks(xc)
axes[0].set_xticklabels(cf_methods, rotation=25, ha="right")
axes[0].set_ylabel("Avg. Interval Length")
axes[0].set_title("Conformal Interval Width (shorter = tighter)")
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(xc, cf["Conf. Coverage"].values, width=bar_w,
            color=cf_colors, edgecolor="white", linewidth=0.8)
axes[1].axhline(0.95, color="k", ls="--", lw=1.5, label="Target 95%")
for v, xi in zip(cf["Conf. Coverage"].values, xc):
    axes[1].text(xi, v - 0.02, f"{v:.3f}", ha="center", va="top",
                 fontsize=ANNOT_FS, color="white", fontweight="bold")
axes[1].set_xticks(xc)
axes[1].set_xticklabels(cf_methods, rotation=25, ha="right")
axes[1].set_ylabel("Empirical Coverage")
axes[1].set_title("Conformal Coverage")
axes[1].set_ylim(0, 1.05)
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

plt.suptitle("MSD (10% subset) — Split Conformal Prediction (α=0.05)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig4_conformal.png"), dpi=150, bbox_inches="tight")
plt.close()

# Fig 5: D-sensitivity (Test/Train MSE vs D) for MLKM and ResKernelNet
ds = pd.read_csv(os.path.join(HERE, "d_sensitivity_table.csv"))
method_styles = {
    "MLKM":         {"color": "#1abc9c", "marker": "o"},
    "ResKernelNet": {"color": "#e91e63", "marker": "s"},
}
D_VALUES = sorted(ds["D"].unique().tolist())

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, metric, title in [
    (axes[0], "Test MSE",  "Test MSE vs D"),
    (axes[1], "Train MSE", "Train MSE vs D"),
]:
    for method, style in method_styles.items():
        sub = ds[ds["Method"] == method].sort_values("D")
        ax.plot(sub["D"].values, sub[metric].values,
                marker=style["marker"], color=style["color"],
                linewidth=2.5, markersize=12, label=method)
        for D, v in zip(sub["D"].values, sub[metric].values):
            ax.annotate(f"{v:.2f}", (D, v),
                        textcoords="offset points", xytext=(0, 12),
                        ha="center", fontsize=ANNOT_FS, color=style["color"])
    ax.set_xlabel("D")
    ax.set_ylabel(metric)
    ax.set_title(title, fontweight="bold")
    ax.set_xticks(D_VALUES)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle("MSD (10% subset) — D-Sensitivity: MLKM vs ResKernelNet", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig5_d_sensitivity.png"), dpi=150, bbox_inches="tight")
plt.close()

print(f"Wrote 5 figures to {OUT}")
