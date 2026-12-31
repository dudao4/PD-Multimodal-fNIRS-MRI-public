from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PKG = Path(__file__).resolve().parents[1]


def main():
    tables = PKG / "tables"
    data = pd.read_csv(tables / "dti_sitting_fnirs_merged_18.csv")
    results = pd.read_csv(tables / "stats_dti_sitting_fnirs_planA.csv").set_index(
        ["dti_metric", "fnirs_or_bold_metric"]
    )
    panels = [
        ("FA_mc_CorticoStriatal", "SitTask_Motor_ON", "Cortico-striatal FA tracks motor activation", "Cortico-striatal FA", "Sitting motor activation ON (μM)", "#26547C"),
        ("FA_mc_Corticothalamic", "SitTask_Motor_ON", "Cortico-thalamic FA tracks motor activation", "Cortico-thalamic FA", "Sitting motor activation ON (μM)", "#06A77D"),
        ("MD_mc_CorticoStriatal", "SitRest_WholeNet_coh_ON_minus_OFF", "Cortico-striatal MD tracks coherence change", "Cortico-striatal MD (10⁻³ mm²/s)", "Sitting rest coherence change (ON − OFF)", "#D95F02"),
        ("MD_mc_CC", "SitRest_PFC_RL_z_Mean", "Callosal MD tracks homotopic PFC connectivity", "Corpus callosum MD (10⁻³ mm²/s)", "Sitting rest PFC connectivity (Fisher z)", "#7570B3"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for letter, ax, (tract, endpoint, title, xlabel, ylabel, color) in zip("abcd", axes.flat, panels):
        row = results.loc[(tract, endpoint)]
        pairs = data[[tract, endpoint]].dropna()
        x, y = pairs.to_numpy().T
        if len(x) != row.n:
            raise ValueError(f"Sample count mismatch for {tract}, {endpoint}")
        fit = stats.linregress(x, y)
        if not np.isclose(fit.rvalue, row.pearson_r, atol=5.1e-5):
            raise ValueError(f"Pearson r mismatch for {tract}, {endpoint}")
        grid = np.linspace(x.min(), x.max(), 100)
        fitted = fit.intercept + fit.slope * grid
        residual = y - fit.intercept - fit.slope * x
        se = np.sqrt(np.sum(residual**2) / (len(x) - 2))
        ci = stats.t.ppf(.975, len(x) - 2) * se * np.sqrt(
            1 / len(x) + (grid - x.mean())**2 / np.sum((x - x.mean())**2)
        )
        ax.fill_between(grid, fitted - ci, fitted + ci, color=color, alpha=.15)
        ax.plot(grid, fitted, color=color)
        ax.scatter(x, y, color=color, edgecolors="white", zorder=3)
        ax.set(title=f"{letter}  {title}", xlabel=xlabel, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(
            .03, .97, f"n = {len(x)} | r = {row.pearson_r:.3f} (p = {row.pearson_p:.4f})\n"
            f"ρ = {row.spearman_rho:.4f} (p = {row.spearman_p:.4f})\n"
            f"Within-family Spearman q = {row.q_bh_family_spearman:.4f}\n"
            f"Affine-scale-adj ρ = {row.icv_adj_rho:+.3f} (p = {row.icv_adj_p:.4f})",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(facecolor="white", edgecolor="#cccccc", boxstyle="round"),
        )
        ax.margins(y=.23)
    fig.savefig(PKG / "figures" / "FigS3_DTI_Sitting_fNIRS_Coupling.png", dpi=300)


if __name__ == "__main__":
    main()
