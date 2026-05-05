"""Re-render Matérn-kernel figures from saved CSVs with larger fonts.

Reproduces every Matérn figure whose source data is in the saved CSVs:
- matern_nD_sensitivity.csv          (median-γ heuristic, ν ∈ {0.5, 1.5, 2.5})
- matern_nD_sensitivity_gamma1.csv   (γ=1 fixed,           ν ∈ {0.5, 1.5, 2.5})
- matern_nD_sensitivity_high_nu.csv  (γ=1 fixed,           ν ∈ {3.5, 5, 7.5})
- matern_nD_sensitivity_both_layers.csv         (median γ, ν ∈ {15, 20, 30})
- matern_nD_sensitivity_both_layers_gamma1.csv  (γ=1,      ν ∈ {15, 20, 30})

Run:
    /Users/wanghd/Desktop/Research/Dai/Multi_layer_kernel_machines/\
        Multi-Layer-Kernel-Machine/venv/bin/python replot_matern.py
"""
import os
import warnings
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

# Style (matches notebook)
NU_COLORS = {0.5: "#e74c3c", 1.5: "#3498db", 2.5: "#2ecc71",
             3.5: "#9b59b6", 5.0: "#e67e22", 7.5: "#1abc9c",
             15: "#34495e",  20: "#c0392b",  30: "#16a085"}
NU_MARKERS = {0.5: "o", 1.5: "s", 2.5: "^",
              3.5: "D", 5.0: "v", 7.5: "P",
              15: "X",  20: "*", 30: "h"}


def theoretical_alpha(nu, d=2):
    """Exponent α in D ≳ n^α from the excess-risk bound (Matérn-ν, dim d)."""
    s = nu + d / 2.0
    return 2 * s / (2 * s + d)


def power_model(n, c, alpha):
    return c * n ** alpha


def compute_D_star(df_nu, n_grid, thresh=1.20):
    out = []
    for n in n_grid:
        sub = df_nu[df_nu["n"] == n]
        best = sub["test_mse"].min()
        out.append(float(sub.loc[sub["test_mse"] <= thresh * best, "D"].min()))
    return np.array(out)


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


# ──────────────────────────────────────────────────────────────────────────
# Per-CSV figures
# ──────────────────────────────────────────────────────────────────────────
def plot_mse_vs_D_curves(df, nu_values, gamma_label, title_suffix, fname,
                         big_fonts=False, plain_numeric=False):
    """1×3 panel: Test MSE vs D, one panel per ν, curves coloured by n."""
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    n_grid = sorted(df["n"].unique().tolist())
    palette = plt.cm.plasma(np.linspace(0.1, 0.9, len(n_grid)))

    if big_fonts:
        fs_sup, fs_title, fs_axlab, fs_tick, fs_legend = 28, 24, 24, 20, 14
    else:
        fs_sup, fs_title, fs_axlab, fs_tick, fs_legend = 24, 22, 20, 18, 10

    fig, axes = plt.subplots(1, len(nu_values), figsize=(8 * len(nu_values), 7), squeeze=False)
    axes = axes.ravel()
    for i, nu in enumerate(nu_values):
        ax = axes[i]
        df_nu = df[df["nu"] == nu]
        for j, n in enumerate(n_grid):
            sub = df_nu[df_nu["n"] == n].sort_values("D")
            ax.plot(sub["D"], sub["test_mse"], marker="o", color=palette[j],
                    label=f"n={n}", lw=2, ms=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if plain_numeric:
            sf = ScalarFormatter()
            sf.set_scientific(False)
            ax.yaxis.set_major_formatter(sf)
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("D", fontsize=fs_axlab)
        ax.set_ylabel("Test MSE (log)", fontsize=fs_axlab)
        ax.set_title(f"Matérn ν={nu}  ({gamma_label})", fontsize=fs_title)
        ax.tick_params(axis="both", labelsize=fs_tick)
        ax.legend(fontsize=fs_legend, loc="upper right" if big_fonts else "best")
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"Test MSE vs D  {title_suffix}", fontsize=fs_sup)
    plt.tight_layout()
    _save(fig, fname)


def plot_heatmaps(df, nu_values, title_suffix, fname):
    """1×3 panel of (n, D) MSE heatmaps."""
    fig, axes = plt.subplots(1, len(nu_values), figsize=(9 * len(nu_values), 7), squeeze=False)
    axes = axes.ravel()
    for i, nu in enumerate(nu_values):
        df_nu = df[df["nu"] == nu]
        pivot = df_nu.pivot(index="n", columns="D", values="test_mse").sort_index()
        Ds = pivot.columns.values
        ns = pivot.index.values
        ax = axes[i]
        im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", origin="upper")
        ax.set_xticks(np.arange(len(Ds)))
        ax.set_xticklabels(Ds, rotation=45, fontsize=12)
        ax.set_yticks(np.arange(len(ns)))
        ax.set_yticklabels(ns, fontsize=14)
        ax.set_xlabel("D")
        ax.set_ylabel("n")
        ax.set_title(f"Test MSE  (Matérn ν={nu})")
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=12)
    plt.suptitle(f"MSE Heatmaps over (n, D) — Matérn  {title_suffix}")
    plt.tight_layout()
    _save(fig, fname)


def plot_D_star_per_nu(df, nu_values, title_suffix, fname, d=2):
    """1×3 panel: empirical D*(n) + power fit + theory line, one panel per ν."""
    n_grid = sorted(df["n"].unique().tolist())
    ns_arr = np.array(n_grid, dtype=float)
    ns_smooth = np.logspace(np.log10(ns_arr.min()), np.log10(ns_arr.max()), 300)

    fig, axes = plt.subplots(1, len(nu_values), figsize=(8 * len(nu_values), 7), squeeze=False)
    axes = axes.ravel()
    for i, nu in enumerate(nu_values):
        ax = axes[i]
        df_nu = df[df["nu"] == nu]
        D_star = compute_D_star(df_nu, n_grid)
        alpha_t = theoretical_alpha(nu, d=d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                popt, _ = curve_fit(power_model, ns_arr, D_star, p0=[2, alpha_t], maxfev=5000)
            except Exception:
                popt = (float(D_star[0] / ns_arr[0] ** alpha_t), alpha_t)
        c_theory = float(D_star[0]) / float(ns_arr[0]) ** alpha_t
        col = NU_COLORS.get(nu, "k")
        mk = NU_MARKERS.get(nu, "o")
        ax.scatter(ns_arr, D_star, s=180, color=col, marker=mk, zorder=5, label="Empirical D*(n)")
        ax.plot(ns_smooth, power_model(ns_smooth, *popt), "-", color=col, lw=2.5,
                label=f"Power fit: {popt[0]:.1f}·n^{popt[1]:.3f}")
        ax.plot(ns_smooth, c_theory * ns_smooth ** alpha_t, "--", color="black", lw=2,
                label=f"Theory: n^{alpha_t:.3f}")
        ax.plot(ns_smooth, 2 * np.sqrt(ns_smooth), ":", color="gray", alpha=0.7, lw=2,
                label=r"Ref: $2\sqrt{n}$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("n (training size)")
        ax.set_ylabel("D*(n)")
        ax.set_title(f"Matérn ν={nu}  (α_th={alpha_t:.3f}, α_fit={popt[1]:.3f})")
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"Matérn D*(n) Scaling vs Theoretical Prediction  {title_suffix}")
    plt.tight_layout()
    _save(fig, fname)


def plot_D_star_combined(df, nu_values, title, fname, d=2, with_theory=False):
    """Single panel: empirical D*(n) for several ν on one set of axes."""
    n_grid = sorted(df["n"].unique().tolist())
    ns_arr = np.array(n_grid, dtype=float)
    ns_smooth = np.logspace(np.log10(ns_arr.min()), np.log10(ns_arr.max()), 300)

    fig, ax = plt.subplots(figsize=(13, 8))
    for nu in nu_values:
        df_nu = df[df["nu"] == nu]
        D_star = compute_D_star(df_nu, n_grid)
        alpha_t = theoretical_alpha(nu, d=d)
        col = NU_COLORS.get(nu, "k")
        mk = NU_MARKERS.get(nu, "o")
        ax.scatter(ns_arr, D_star, s=160, color=col, marker=mk, zorder=5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                popt, _ = curve_fit(power_model, ns_arr, D_star, p0=[2, alpha_t], maxfev=5000)
                ax.plot(ns_smooth, power_model(ns_smooth, *popt), "-", color=col, lw=2.5,
                        label=f"ν={nu}  fit: {popt[0]:.1f}·n^{popt[1]:.3f}  (theory α={alpha_t:.3f})")
            except Exception:
                c = float(D_star[0]) / float(ns_arr[0]) ** alpha_t
                ax.plot(ns_smooth, c * ns_smooth ** alpha_t, "--", color=col, lw=2,
                        label=f"ν={nu}  theory: n^{alpha_t:.3f}")
        if with_theory:
            c_theory = float(D_star[0]) / float(ns_arr[0]) ** alpha_t
            ax.plot(ns_smooth, c_theory * ns_smooth ** alpha_t, "--", color=col, lw=1.5, alpha=0.5)
    ax.plot(ns_smooth, np.sqrt(ns_smooth), "k:", alpha=0.6, lw=2, label=r"Ref: $\sqrt{n}$")
    ax.plot(ns_smooth, 5 * np.log(ns_smooth), ":", color="gray", alpha=0.6, lw=2,
            label=r"Ref: $5\log(n)$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n (training size)")
    ax.set_ylabel("D*(n)  [20% threshold]")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, fname)


def plot_D_star_grand_all_regimes(low_nu_df, high_nu_df, both_layers_df, fname):
    """Combined D*(n) across all three regimes (low-ν, high-ν, both-layers)."""
    fig, ax = plt.subplots(figsize=(14, 9))

    def _scatter(df, nu_values, d_dim, marker_size=160):
        n_grid = sorted(df["n"].unique().tolist())
        ns_arr = np.array(n_grid, dtype=float)
        ns_smooth = np.logspace(np.log10(ns_arr.min()), np.log10(ns_arr.max()), 200)
        for nu in nu_values:
            df_nu = df[df["nu"] == nu]
            D_star = compute_D_star(df_nu, n_grid)
            alpha_t = theoretical_alpha(nu, d=d_dim)
            col = NU_COLORS.get(nu, "k")
            mk = NU_MARKERS.get(nu, "o")
            ax.scatter(ns_arr, D_star, s=marker_size, color=col, marker=mk, zorder=5)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    popt, _ = curve_fit(power_model, ns_arr, D_star,
                                        p0=[2, alpha_t], maxfev=5000)
                    ax.plot(ns_smooth, power_model(ns_smooth, *popt), "-", color=col,
                            lw=2.5,
                            label=f"ν={nu} (d={d_dim})  fit: n^{popt[1]:.3f}  (theory α={alpha_t:.3f})")
                except Exception:
                    c = float(D_star[0]) / float(ns_arr[0]) ** alpha_t
                    ax.plot(ns_smooth, c * ns_smooth ** alpha_t, "--", color=col, lw=2,
                            label=f"ν={nu} (d={d_dim})  theory: n^{alpha_t:.3f}")

    _scatter(low_nu_df, [0.5, 1.5, 2.5], 2)
    _scatter(high_nu_df, [3.5, 5.0, 7.5], 2)
    _scatter(both_layers_df, [15, 20, 30], 2)

    ns_smooth = np.logspace(np.log10(180), np.log10(9000), 200)
    ax.plot(ns_smooth, np.sqrt(ns_smooth), "k:", lw=2, alpha=0.6, label=r"Ref: $\sqrt{n}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n (training size)")
    ax.set_ylabel("D*(n)  [20% threshold]")
    ax.set_title("D*(n) Across All Regimes — Matérn (γ=1 fixed)")
    ax.legend(ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, fname)


# ──────────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────────
def main():
    df_med   = pd.read_csv(os.path.join(HERE, "matern_nD_sensitivity.csv"))
    df_g1    = pd.read_csv(os.path.join(HERE, "matern_nD_sensitivity_gamma1.csv"))
    df_high  = pd.read_csv(os.path.join(HERE, "matern_nD_sensitivity_high_nu.csv"))
    df_both     = pd.read_csv(os.path.join(HERE, "matern_nD_sensitivity_both_layers.csv"))
    df_both_g1  = pd.read_csv(os.path.join(HERE, "matern_nD_sensitivity_both_layers_gamma1.csv"))

    # ── median-γ heuristic, low-ν regime
    plot_mse_vs_D_curves(df_med, [0.5, 1.5, 2.5], "median γ",
                         "(median γ, d=2, σ=0.01)", "matern_mse_vs_D_curves.png")
    plot_heatmaps(df_med, [0.5, 1.5, 2.5],
                  "(median γ, d=2, σ=0.01)", "matern_mse_heatmaps.png")
    plot_D_star_per_nu(df_med, [0.5, 1.5, 2.5],
                       "(median γ, d=2, σ=0.01)", "matern_D_star_per_nu.png")
    plot_D_star_combined(df_med, [0.5, 1.5, 2.5],
                         "D*(n) Grows Slower for Smoother Matérn Kernels (median γ)",
                         "matern_D_star_comparison.png")
    plot_D_star_combined(df_med, [0.5, 1.5, 2.5],
                         "Optimal D*(n) Trade-off — Matérn (median γ)",
                         "matern_D_star_tradeoff.png")

    # ── γ=1 fixed, low-ν regime
    plot_mse_vs_D_curves(df_g1, [0.5, 1.5, 2.5], "γ=1 fixed",
                         "(γ=1 fixed, d=2, σ=0.01)", "matern_mse_vs_D_gamma1.png")
    plot_D_star_combined(df_g1, [0.5, 1.5, 2.5],
                         "Optimal D*(n) Trade-off — Matérn (γ=1 fixed)",
                         "matern_D_star_tradeoff_gamma1.png")

    # ── γ=1 fixed, high-ν regime
    plot_mse_vs_D_curves(df_high, [3.5, 5.0, 7.5], "γ=1 fixed",
                         "(γ=1 fixed, ν ∈ {3.5,5,7.5}, d=2, σ=0.01)",
                         "matern_mse_vs_D_high_nu.png")

    # ── Both-layers regime (median γ and γ=1)
    plot_mse_vs_D_curves(df_both, [15, 20, 30], "both-layers, median γ",
                         "Both Layers ν > 3d_l/2, median γ  (d₁=2, d₂=8)",
                         "matern_mse_vs_D_both_layers.png")
    plot_mse_vs_D_curves(df_both_g1, [15, 20, 30], "both-layers, γ=1 fixed",
                         "Both Layers ν > 3d_l/2, γ=1 fixed  (d₁=2, d₂=8)",
                         "matern_mse_vs_D_both_layers_gamma1.png",
                         big_fonts=True)

    # ── Combined D*(n) across all single-layer ν values (low + high), γ=1
    df_all_nu_g1 = pd.concat([df_g1, df_high], ignore_index=True)
    plot_D_star_combined(df_all_nu_g1, [0.5, 1.5, 2.5, 3.5, 5.0, 7.5],
                         "D*(n) Across All Single-Layer ν (γ=1 fixed)",
                         "matern_D_star_all_nu_combined.png")

    # ── Grand combined plot: low-ν, high-ν, both-layers (γ=1)
    plot_D_star_grand_all_regimes(df_g1, df_high, df_both_g1,
                                  "matern_D_star_grand_all_regimes.png")

    print(f"\nDone. Output: {OUT}")


if __name__ == "__main__":
    main()
