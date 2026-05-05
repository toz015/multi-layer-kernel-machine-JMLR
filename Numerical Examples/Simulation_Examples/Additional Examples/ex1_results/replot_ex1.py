"""Re-render Two-Dimensional Example 1 figures from saved CSVs with larger fonts.

Reproduces every figure whose source data is in CSV form. Plots that depend on
per-epoch loss arrays (sec1_training_curves_*) or model predictions on a grid
(sec1_prediction_surfaces_*, sec1_true_surface) are skipped; see
replots/README.txt.

Run with the project's MLKM venv:

    /Users/wanghd/Desktop/Research/Dai/Multi_layer_kernel_machines/\
        Multi-Layer-Kernel-Machine/venv/bin/python replot_ex1.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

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
ANNOT_FS = 12

METHOD_COLORS = {
    "DNN": "b",
    "ResNet": "g",
    "MLKM": "r",
    "ResKernelNet": "m",
    "DKL": "orange",
    "DGP": "cyan",
}


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


# ──────────────────────────────────────────────────────────────────────────
# sec1 — comparison across σ ∈ {0.01, 0.1, 0.5}
# ──────────────────────────────────────────────────────────────────────────
def plot_sec1_comparison_all_sigma():
    mse = pd.read_csv(os.path.join(HERE, "sec1_mse_all_sigma.csv")).set_index("Method")
    cf = pd.read_csv(os.path.join(HERE, "sec1_conformal_all_sigma.csv")).set_index("Method")
    methods = mse.index.tolist()
    sigmas = ["σ=0.01", "σ=0.1", "σ=0.5"]
    sigma_colors = ["#3498db", "#e67e22", "#e74c3c"]
    x = np.arange(len(methods))
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for k, (s, c) in enumerate(zip(sigmas, sigma_colors)):
        axes[0].bar(x + k * w, mse[s].values, width=w, color=c, label=s)
        axes[1].bar(x + k * w, cf[s].values,  width=w, color=c, label=s)
    for ax, title, ylabel in [
        (axes[0], "Test MSE (log scale)", "MSE"),
        (axes[1], "Conformal Interval (log scale)", "Interval length"),
    ]:
        ax.set_yscale("log")
        ax.set_xticks(x + w)
        ax.set_xticklabels(methods, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    plt.suptitle("All Methods — σ ∈ {0.01, 0.1, 0.5}  (n=5000)")
    plt.tight_layout()
    _save(fig, "sec1_comparison_all_sigma.png")


# ──────────────────────────────────────────────────────────────────────────
# sec2 — sample-size / conformal-interval scaling
# ──────────────────────────────────────────────────────────────────────────
def _sec2_three_panel(df, sigma_label, fname):
    ns = df["n"].values
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    for label, c in METHOD_COLORS.items():
        axes[0].plot(ns, df[f"{label}_test"],     marker="o", color=c, label=label, lw=2, ms=9)
        axes[1].plot(ns, df[f"{label}_interval"], marker="o", color=c, label=label, lw=2, ms=9)
        axes[2].plot(ns, df[f"{label}_time"],     marker="o", color=c, label=label, lw=2, ms=9)
    for ax, title, ylabel in [
        (axes[0], "Test MSE vs n",                  "MSE (log)"),
        (axes[1], "Split Conformal Interval vs n",  "Interval length (log)"),
        (axes[2], "Training Time vs n  (scalability)", "Time (s, log)"),
    ]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training set size n")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"Effect of Sample Size (Example 1, σ={sigma_label})")
    plt.tight_layout()
    _save(fig, fname)


def _sec2_conformal_only(df, sigma_label, fname):
    ns = df["n"].values
    fig, ax = plt.subplots(figsize=(12, 8))
    for label, c in METHOD_COLORS.items():
        ax.plot(ns, df[f"{label}_interval"], marker="o", color=c, label=label, lw=2.5, ms=12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Training set size n")
    ax.set_ylabel("Split Conformal Interval length")
    ax.set_title(f"Conformal Interval vs Sample Size  (σ={sigma_label})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, fname)


def _sec2_conformal_combined(df_left, sigma_left, df_right, sigma_right, fname):
    """Compact 1×2 panel of Conformal Interval vs n with locally bumped fonts."""
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    fs_sup, fs_title, fs_axlab, fs_tick, fs_legend = 26, 22, 22, 20, 14
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, df, sigma, ms in [(axes[0], df_left, sigma_left, 11),
                              (axes[1], df_right, sigma_right, 8)]:
        ns = df["n"].values
        for label, c in METHOD_COLORS.items():
            ax.plot(ns, df[f"{label}_interval"], marker="o", color=c,
                    label=label, lw=2.5, ms=ms)
        ax.set_xscale("log")
        ax.set_yscale("log")
        sf = ScalarFormatter()
        sf.set_scientific(False)
        ax.yaxis.set_major_formatter(sf)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Training set size n", fontsize=fs_axlab)
        ax.set_ylabel("Split Conformal Interval length", fontsize=fs_axlab)
        ax.set_title(f"σ={sigma}", fontsize=fs_title)
        ax.tick_params(axis="both", labelsize=fs_tick)
        ax.legend(fontsize=fs_legend)
        ax.grid(True, alpha=0.3)
    plt.suptitle("Conformal Interval vs Sample Size", fontsize=fs_sup)
    plt.tight_layout()
    _save(fig, fname)


def plot_sec2():
    df_5  = pd.read_csv(os.path.join(HERE, "sec2_sample_size_results.csv"))
    df_01 = pd.read_csv(os.path.join(HERE, "sec2_sigma001_sample_size_results.csv"))
    df_1  = pd.read_csv(os.path.join(HERE, "sec2_sigma01_sample_size_results.csv"))

    _sec2_three_panel(df_5,  "0.5",  "sec2_sample_size.png")
    _sec2_three_panel(df_01, "0.01", "sec2_sigma001_sample_size.png")
    _sec2_three_panel(df_1,  "0.1",  "sec2_sigma01_sample_size.png")

    _sec2_conformal_only(df_5,  "0.5",  "sec2_conformal_interval_vs_n.png")
    _sec2_conformal_only(df_5,  "0.5",  "sec2_sigma05_conformal_interval_vs_n.png")
    _sec2_conformal_only(df_01, "0.01", "sec2_sigma001_conformal_interval_vs_n.png")
    _sec2_conformal_only(df_1,  "0.1",  "sec2_sigma01_conformal_interval_vs_n.png")

    # Compact side-by-side combined plot (σ=0.1 and σ=0.5)
    _sec2_conformal_combined(df_1, "0.1", df_5, "0.5",
                             "sec2_conformal_interval_vs_n_combined.png")


# ──────────────────────────────────────────────────────────────────────────
# sec3 — D-sensitivity (MLKM vs ResKernelNet)
# ──────────────────────────────────────────────────────────────────────────
def _sec3_three_panel(df, sigma_label, gamma_label, fname):
    method_colors = {"MLKM": "r", "ResKernelNet": "m"}
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    Ds = df["D"].values

    for label, c in method_colors.items():
        axes[0].plot(Ds, df[f"{label}_test"],  marker="o", ls="-",  color=c, label=f"{label} Test", lw=2.5, ms=10)
        axes[0].plot(Ds, df[f"{label}_train"], marker="o", ls="--", color=c, label=f"{label} Train", lw=2.5, ms=10, alpha=0.55)
        axes[1].plot(Ds, df[f"{label}_interval"], marker="o", color=c, label=label, lw=2.5, ms=10)
        axes[2].plot(Ds, df[f"{label}_ep"],       marker="o", color=c, label=label, lw=2.5, ms=10)

    for ax in axes[:2]:
        ax.axvline(71, color="k", ls=":", alpha=0.6, lw=2, label=r"$D=\sqrt{n}=71$")
    axes[0].set_yscale("log"); axes[0].set_title("MSE vs D");                axes[0].set_ylabel("MSE (log)")
    axes[1].set_yscale("log"); axes[1].set_title("Conformal Interval vs D"); axes[1].set_ylabel("Interval length (log)")
    axes[2].set_title("Epochs to Converge vs D");                            axes[2].set_ylabel("Epochs")
    for ax in axes:
        ax.set_xlabel("D")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"D Sensitivity  (n=5000, γ={gamma_label}, σ={sigma_label})")
    plt.tight_layout()
    _save(fig, fname)


def plot_sec3():
    _sec3_three_panel(pd.read_csv(os.path.join(HERE, "sec3_D_sensitivity_results.csv")),
                      "0.01", "1.0", "sec3_D_sensitivity.png")
    _sec3_three_panel(pd.read_csv(os.path.join(HERE, "sec3_D_sensitivity_results_sigma001.csv")),
                      "0.01", "1.0", "sec3_D_sensitivity_sigma001.png")
    _sec3_three_panel(pd.read_csv(os.path.join(HERE, "sec3_D_sensitivity_results_sigma01.csv")),
                      "0.1", "1.0", "sec3_D_sensitivity_sigma01.png")
    _sec3_three_panel(pd.read_csv(os.path.join(HERE, "sec3_D_sensitivity_fixed_gamma_sigma001_results.csv")),
                      "0.01", "fixed", "sec3_D_sensitivity_fixed_gamma_sigma001.png")


# ──────────────────────────────────────────────────────────────────────────
# sec3b — joint (n, D) sensitivity: heatmaps, mse-vs-D curves, D*(n) scaling
# ──────────────────────────────────────────────────────────────────────────
def _sec3b_heatmaps(df, sigma_label, fname):
    mse_pivot = df.pivot(index="n", columns="D", values="test_mse").sort_index()
    int_pivot = df.pivot(index="n", columns="D", values="interval").sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    for ax, pivot, title, fmt in [
        (axes[0], mse_pivot, "MLKM Test MSE  (rows=n, cols=D)", ".4f"),
        (axes[1], int_pivot, "Conformal Interval (rows=n, cols=D)", ".3f"),
    ]:
        im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", origin="upper")
        ax.set_xticks(np.arange(pivot.shape[1]))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=12)
        ax.set_yticks(np.arange(pivot.shape[0]))
        ax.set_yticklabels(pivot.index)
        ax.set_title(title)
        ax.set_xlabel("D")
        ax.set_ylabel("n")
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=14)
        thresh = pivot.values.max() * 0.6
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                color = "black" if v < thresh else "white"
                ax.text(j, i, format(v, fmt), ha="center", va="center",
                        color=color, fontsize=10)
    plt.suptitle(f"Joint (n, D) Sensitivity — MLKM (σ={sigma_label}, γ=1.0)")
    plt.tight_layout()
    _save(fig, fname)


def _sec3b_mse_vs_D_curves(df, sigma_label, fname):
    n_sizes = sorted(df["n"].unique().tolist())
    palette = plt.cm.plasma(np.linspace(0.1, 0.9, len(n_sizes)))
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for i, n in enumerate(n_sizes):
        sub = df[df["n"] == n].sort_values("D")
        axes[0].plot(sub["D"], sub["test_mse"], marker="o", color=palette[i], label=f"n={n}", lw=2, ms=9)
        axes[1].plot(sub["D"], sub["interval"], marker="o", color=palette[i], label=f"n={n}", lw=2, ms=9)
    for ax, title, ylabel in [
        (axes[0], "Test MSE vs D (each curve = one n)", "MSE (log)"),
        (axes[1], "Conformal Interval vs D",            "Interval (log)"),
    ]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("D")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"MSE and Interval Decrease as D Grows (σ={sigma_label})")
    plt.tight_layout()
    _save(fig, fname)


def _sec3b_mse_vs_D_single(df, sigma_label, fname):
    n_sizes = sorted(df["n"].unique().tolist())
    palette = plt.cm.plasma(np.linspace(0.1, 0.9, len(n_sizes)))
    fig, ax = plt.subplots(figsize=(11, 7))
    for i, n in enumerate(n_sizes):
        sub = df[df["n"] == n].sort_values("D")
        ax.plot(np.arange(len(sub)), sub["test_mse"].values,
                marker="o", color=palette[i], label=f"n={n}", lw=2, ms=9)
    sub0 = df[df["n"] == n_sizes[0]].sort_values("D")
    Ds = sub0["D"].values
    idx = np.arange(0, len(Ds), 2)
    ax.set_xticks(idx)
    ax.set_xticklabels(Ds[idx])
    ax.set_yscale("log")
    ax.set_xlabel("D")
    ax.set_ylabel("MSE (log)")
    ax.set_title(f"Test MSE vs D (σ={sigma_label})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, fname)


def _sec3b_D_star_scaling(df, fname):
    n_sizes = sorted(df["n"].unique().tolist())
    D_star_mse, D_star_int = [], []
    for n in n_sizes:
        sub = df[df["n"] == n]
        thresh_mse = 1.20 * sub["test_mse"].min()
        thresh_int = 1.20 * sub["interval"].min()
        D_star_mse.append(sub.loc[sub["test_mse"] <= thresh_mse, "D"].min())
        D_star_int.append(sub.loc[sub["interval"]  <= thresh_int, "D"].min())
    D_star_mse = np.array(D_star_mse, dtype=float)
    D_star_int = np.array(D_star_int, dtype=float)
    ns = np.array(n_sizes, dtype=float)

    def log_model(n, a, b):       return a * np.log(n) + b
    def power_model(n, a, alpha): return a * n ** alpha

    popt_log, _ = curve_fit(log_model,   ns, D_star_mse, p0=[5, -10],  maxfev=5000)
    popt_pow, _ = curve_fit(power_model, ns, D_star_mse, p0=[1, 0.3],  maxfev=5000)
    ns_smooth = np.logspace(np.log10(ns.min()), np.log10(ns.max()), 200)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.scatter(ns, D_star_mse, s=160, zorder=5, color="red",
               label="D*(n) — MSE plateau (20%)")
    ax.scatter(ns, D_star_int, s=160, zorder=5, color="purple", marker="s",
               label="D*(n) — Interval plateau (20%)")
    ax.plot(ns_smooth, log_model(ns_smooth, *popt_log), "r--", lw=2.5,
            label=f"Fit: {popt_log[0]:.1f}·log(n){popt_log[1]:+.1f}")
    ax.plot(ns_smooth, power_model(ns_smooth, *popt_pow), "b--", lw=2.5,
            label=f"Fit: {popt_pow[0]:.2f}·n^{popt_pow[1]:.2f}")
    ax.plot(ns_smooth, np.sqrt(ns_smooth),    "g-.", lw=2, alpha=0.75, label=r"Reference: $\sqrt{n}$")
    ax.plot(ns_smooth, 5 * np.log(ns_smooth), "k:",  lw=2, alpha=0.75, label=r"Reference: $5\log(n)$")
    ax.plot(ns_smooth, 2 * ns_smooth ** 0.25, ls=":", color="magenta", lw=2, alpha=0.75,
            label=r"Reference: $2 n^{1/4}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n (training size, log scale)")
    ax.set_ylabel("D*")
    ax.set_title("How D* Scales with n — Empirical vs Theoretical")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, fname)


def plot_sec3b():
    df_001 = pd.read_csv(os.path.join(HERE, "sec3b_nD_grid_results.csv"))
    df_01  = pd.read_csv(os.path.join(HERE, "sec3b_nD_grid_results_sigma01.csv"))
    df_fg_001 = pd.read_csv(os.path.join(HERE, "sec3b_fixed_gamma_nD_grid_sigma001.csv"))
    df_fg_01  = pd.read_csv(os.path.join(HERE, "sec3b_fixed_gamma_nD_grid_sigma01.csv"))

    _sec3b_heatmaps(df_001, "0.01", "sec3b_heatmaps.png")
    _sec3b_heatmaps(df_01,  "0.1",  "sec3b_heatmaps_sigma01.png")

    _sec3b_mse_vs_D_curves(df_001, "0.01", "sec3b_mse_vs_D_curves.png")
    _sec3b_mse_vs_D_curves(df_01,  "0.1",  "sec3b_mse_vs_D_curves_sigma01.png")
    _sec3b_mse_vs_D_single(df_01,  "0.1",  "sec3b_mse_vs_D_sigma01.png")

    _sec3b_D_star_scaling(df_001, "sec3b_D_star_scaling.png")
    _sec3b_D_star_scaling(df_01,  "sec3b_D_star_scaling_sigma01.png")

    _sec3b_mse_vs_D_curves(df_fg_001, "0.01 (fixed γ)", "sec3b_fixed_gamma_nD_plot_sigma001.png")
    _sec3b_mse_vs_D_curves(df_fg_01,  "0.1 (fixed γ)",  "sec3b_fixed_gamma_nD_plot_sigma01.png")


# ──────────────────────────────────────────────────────────────────────────
# sec4 — γ sensitivity (best-effort: original plotting code not in notebook)
# ──────────────────────────────────────────────────────────────────────────
def plot_sec4():
    df = pd.read_csv(os.path.join(HERE, "sec4_gamma_results.csv"))
    med = pd.read_csv(os.path.join(HERE, "sec4_gamma_median_test.csv"))

    # sec4_gamma_sensitivity.png — 1×2: Test MSE vs γ, Interval vs γ
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for label, c in [("MLKM", "r"), ("ResKernelNet", "m")]:
        axes[0].plot(df["gamma"], df[f"{label}_test"],     marker="o", color=c, label=label, lw=2.5, ms=10)
        axes[1].plot(df["gamma"], df[f"{label}_interval"], marker="o", color=c, label=label, lw=2.5, ms=10)
    for ax, title, ylabel in [
        (axes[0], "Test MSE vs γ",            "MSE (log)"),
        (axes[1], "Conformal Interval vs γ",  "Interval length (log)"),
    ]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("γ (kernel bandwidth)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle("γ Sensitivity — MLKM vs ResKernelNet")
    plt.tight_layout()
    _save(fig, "sec4_gamma_sensitivity.png")

    # sec4_gamma_median_highlighted.png — same plot, but mark γ_median for each model
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    style = {"MLKM": "r", "ResKernelNet": "m"}
    for label, c in style.items():
        axes[0].plot(df["gamma"], df[f"{label}_test"],     marker="o", color=c, label=label, lw=2.5, ms=10)
        axes[1].plot(df["gamma"], df[f"{label}_interval"], marker="o", color=c, label=label, lw=2.5, ms=10)
    for _, row in med.iterrows():
        gm = row["gamma_median"]
        for ax, ycol in [(axes[0], "MSE_at_median"), (axes[1], "Interval_at_median")]:
            ax.axvline(gm, color=style[row["Model"]], ls="--", alpha=0.6, lw=2)
            ax.scatter([gm], [row[ycol]], s=260, marker="*",
                       color=style[row["Model"]], edgecolor="black", zorder=6,
                       label=f"{row['Model']} γ_median={gm:.3f}")
    for ax, title, ylabel in [
        (axes[0], "Test MSE vs γ  (γ_median highlighted)",            "MSE (log)"),
        (axes[1], "Conformal Interval vs γ  (γ_median highlighted)",  "Interval length (log)"),
    ]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("γ (kernel bandwidth)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle("γ Sensitivity with Median Heuristic")
    plt.tight_layout()
    _save(fig, "sec4_gamma_median_highlighted.png")


if __name__ == "__main__":
    print("sec1...");   plot_sec1_comparison_all_sigma()
    print("sec2...");   plot_sec2()
    print("sec3...");   plot_sec3()
    print("sec3b..."); plot_sec3b()
    print("sec4...");   plot_sec4()
    print(f"\nDone. Output: {OUT}")
