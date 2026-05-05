Larger-font replots regenerated from the saved CSVs.

Generator: ../replot_matern.py

Regenerated (12 PNGs):
    matern_mse_vs_D_curves.png                   (median γ, ν ∈ {0.5, 1.5, 2.5})
    matern_mse_heatmaps.png                      (median γ)
    matern_D_star_per_nu.png                     (median γ, per-ν panels with theory)
    matern_D_star_comparison.png                 (median γ, combined)
    matern_D_star_tradeoff.png                   (median γ, combined with theory)

    matern_mse_vs_D_gamma1.png                   (γ=1 fixed, ν ∈ {0.5, 1.5, 2.5})
    matern_D_star_tradeoff_gamma1.png            (γ=1 fixed, combined)

    matern_mse_vs_D_high_nu.png                  (γ=1 fixed, ν ∈ {3.5, 5, 7.5})

    matern_mse_vs_D_both_layers.png              (median γ, ν ∈ {15, 20, 30})
    matern_mse_vs_D_both_layers_gamma1.png       (γ=1 fixed, both layers)

    matern_D_star_all_nu_combined.png            (γ=1, all single-layer ν together)
    matern_D_star_grand_all_regimes.png          (γ=1, low-ν + high-ν + both-layers)

Source CSVs:
    matern_nD_sensitivity.csv                       (median γ, ν ∈ {0.5, 1.5, 2.5})
    matern_nD_sensitivity_gamma1.csv                (γ=1 fixed, ν ∈ {0.5, 1.5, 2.5})
    matern_nD_sensitivity_high_nu.csv               (γ=1 fixed, ν ∈ {3.5, 5, 7.5})
    matern_nD_sensitivity_both_layers.csv           (median γ, ν ∈ {15, 20, 30})
    matern_nD_sensitivity_both_layers_gamma1.csv    (γ=1 fixed, ν ∈ {15, 20, 30})

Notes:
- The originals for matern_D_star_all_nu_combined.png and
  matern_D_star_grand_all_regimes.png had no plotting code in the notebook;
  the regenerated versions are sensible reconstructions from the CSVs.
- Font scheme: rcParams font.size 18, titles 22, labels 20, ticks 18, legend 18, suptitle 24.
