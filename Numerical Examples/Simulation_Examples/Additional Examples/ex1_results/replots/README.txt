Larger-font replots regenerated from the saved CSVs.

Generator: ../replot_ex1.py

Regenerated (22 PNGs):
    sec1_comparison_all_sigma.png

    sec2_sample_size.png
    sec2_sigma001_sample_size.png
    sec2_sigma01_sample_size.png
    sec2_conformal_interval_vs_n.png
    sec2_sigma05_conformal_interval_vs_n.png
    sec2_sigma001_conformal_interval_vs_n.png
    sec2_sigma01_conformal_interval_vs_n.png

    sec3_D_sensitivity.png
    sec3_D_sensitivity_sigma001.png
    sec3_D_sensitivity_sigma01.png
    sec3_D_sensitivity_fixed_gamma_sigma001.png

    sec3b_heatmaps.png
    sec3b_heatmaps_sigma01.png
    sec3b_mse_vs_D_curves.png
    sec3b_mse_vs_D_curves_sigma01.png
    sec3b_mse_vs_D_sigma01.png
    sec3b_D_star_scaling.png            (the "Optimal D*(n)" scaling figure)
    sec3b_D_star_scaling_sigma01.png
    sec3b_fixed_gamma_nD_plot_sigma001.png
    sec3b_fixed_gamma_nD_plot_sigma01.png

    sec4_gamma_sensitivity.png
    sec4_gamma_median_highlighted.png

NOT regenerated (no source CSV — would require re-running training):
    sec1_training_curves_sigma{0001,001,01,05,10}.png  (per-epoch loss arrays)
    sec1_prediction_surfaces.png and sec1_prediction_surfaces_sigma*.png
        (model predictions on a 2-D grid)
    sec1_true_surface.png                              (true f* on the grid)
    sect1_conformal_traintime_plot.png                 (no matching CSV)

NOT regenerated (no plotting code located in the source notebook for them):
    sec3b_log_accel_A_relative_mse.png
    sec3b_log_accel_A_relative_mse_sigma01.png
    sec3b_log_accel_BC_Deff_scaling.png
    sec3b_log_accel_BC_Deff_scaling_sigma01.png
    These were apparently produced by an ad-hoc script that isn't in the
    notebook. The data is in sec3b_nD_grid_results*.csv if you want to recreate
    them later.

Notes:
- Font scheme: rcParams font.size 18, titles 22, labels 20, ticks 18, legend 18, suptitle 24.
- sec3_D_sensitivity_fixed_gamma_sigma001.png is rendered from
  sec3_D_sensitivity_fixed_gamma_sigma001_results.csv using the same layout as the other
  sec3_D_sensitivity_*.png plots.
- sec4_gamma_sensitivity.png and sec4_gamma_median_highlighted.png are best-effort
  reconstructions; the originals were created by ad-hoc code not in the notebook.
