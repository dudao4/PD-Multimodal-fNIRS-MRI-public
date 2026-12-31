from study_paths import configured_path
# -*- coding: utf-8 -*-
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

V3_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v3_deep'))
V4_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri'))
FIG_DIR = V4_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mri = pd.read_csv(V4_ROOT / "mri_dti_t1_features.csv")
m3 = pd.read_csv(V3_ROOT / "moduleB_gait_nei" / "master_subject_v3.csv")
u27 = pd.read_csv(V3_ROOT / "moduleB_gait_nei" / "updrs_complete_30_27paired.csv")

df = mri.merge(m3, on="subject", how="left").merge(
    u27[["subject", "updrs_off", "updrs_on", "updrs_imp_pct"]], on="subject", how="left"
)
df.to_csv(V4_ROOT / "master_multimodal_v4.csv", index=False, encoding="utf-8-sig")

CORE_ENDPOINTS = [
    "tddr_cbsi_PFC_threeway",
    "tddr_cbsi_Motor_threeway",
    "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF",
    "WholeNet_coh_ON_minus_OFF",
    "median_cycle_s_ON_minus_OFF_pct",
    "median_walk_lap_s_ON_minus_OFF_pct",
    "prolonged_turn_gt5s_pct_ON_minus_OFF",
    "updrs_imp_pct",
]

PRIMARY_STRUCT = [
    ("DTI_Primary", "WM_FPM_Composite_FA"),
    ("DTI_Primary", "WM_FPM_Composite_MD"),
    ("T1_Primary", "GM_FPM_Composite_logJ_nl"),
    ("T1_Primary", "GM_Striatum_BG_logJ_nl"),
]

EXPLORATORY_STRUCT = [
    ("DTI_Tract", "FA_SLF"),
    ("DTI_Tract", "FA_Corpus_Callosum"),
    ("DTI_Tract", "FA_CST"),
    ("DTI_Tract", "FA_CorticoStriatal"),
    ("DTI_Tract", "FA_Corticothalamic"),
    ("DTI_Tract", "MD_SLF"),
    ("DTI_Tract", "MD_Corpus_Callosum"),
    ("DTI_Tract", "MD_CST"),
    ("T1_Region", "GM_PFC_logJ_nl"),
    ("T1_Region", "GM_Motor_logJ_nl"),
    ("T1_Region", "GM_Parietal_logJ_nl"),
    ("T1_Region", "GM_SN_STN_logJ_nl"),
]

rows = []
for tier, scol in PRIMARY_STRUCT + EXPLORATORY_STRUCT:
    for ep in CORE_ENDPOINTS:
        sub = df[[scol, ep]].dropna()
        if len(sub) < 10:
            continue
        rp, pp = pearsonr(sub[scol], sub[ep])
        rs, ps = spearmanr(sub[scol], sub[ep])
        rows.append(
            {
                "tier": tier,
                "struct_metric": scol,
                "endpoint": ep,
                "n": len(sub),
                "pearson_r": round(float(rp), 4),
                "pearson_p": round(float(pp), 5),
                "spearman_rho": round(float(rs), 4),
                "spearman_p": round(float(ps), 5),
            }
        )

res_df = pd.DataFrame(rows)
res_df["q_bh_within_tier"] = np.nan
for tier, idx in res_df.groupby("tier").groups.items():
    res_df.loc[idx, "q_bh_within_tier"] = np.round(
        multipletests(res_df.loc[idx, "spearman_p"], method="fdr_bh")[1], 5
    )
res_df = res_df.sort_values(["tier", "spearman_p"])
res_df.to_csv(V4_ROOT / "stats_multimodal_v4.csv", index=False, encoding="utf-8-sig")


def partial_corr(data, x_col, y_col, cov_cols):
    sub = data[[x_col, y_col] + cov_cols].dropna()
    X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy() for c in cov_cols])
    rx = sub[x_col].to_numpy() - X @ np.linalg.lstsq(X, sub[x_col].to_numpy(), rcond=None)[0]
    ry = sub[y_col].to_numpy() - X @ np.linalg.lstsq(X, sub[y_col].to_numpy(), rcond=None)[0]
    rp, pp = pearsonr(rx, ry)
    rs, ps = spearmanr(rx, ry)
    return len(sub), round(float(rp), 4), round(float(pp), 5), round(float(rs), 4), round(float(ps), 5)


# Atrophy-adjusted partial correlations (controlling for GM_FPM_Composite_logJ_nl & T1_log_affine_scale)
p_rows = []
covs = ["GM_FPM_Composite_logJ_nl", "T1_log_affine_scale"]
for x_c, y_c, lbl in [
    ("median_walk_lap_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", "Walk Speedup vs PFC 3-Way"),
    ("median_cycle_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", "Full Cycle Speedup vs PFC 3-Way"),
    ("updrs_imp_pct", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", "ΔUPDRS% vs Parietal Turn-Walk Restoration"),
    ("updrs_off", "median_cycle_s_ON_minus_OFF_pct", "UPDRS_OFF vs Full Cycle Speedup"),
]:
    sub_raw = df[[x_c, y_c] + covs].dropna()
    r0, p0 = pearsonr(sub_raw[x_c], sub_raw[y_c])
    rho0, prho0 = spearmanr(sub_raw[x_c], sub_raw[y_c])
    n_p, rp, pp, rs, ps = partial_corr(df, x_c, y_c, covs)
    p_rows.append(
        {
            "pair": lbl,
            "n": n_p,
            "unadj_r": round(float(r0), 4),
            "unadj_p": round(float(p0), 5),
            "adj_atrophy_r": rp,
            "adj_atrophy_p": pp,
            "unadj_rho": round(float(rho0), 4),
            "unadj_p_rho": round(float(prho0), 5),
            "adj_atrophy_rho": rs,
            "adj_atrophy_p_rho": ps,
        }
    )
p_df = pd.DataFrame(p_rows)
p_df.to_csv(V4_ROOT / "stats_atrophy_adjusted_partial.csv", index=False, encoding="utf-8-sig")

# Plot top 4 multimodal scatter panels (2 DTI + 2 T1)
dti_top = res_df[res_df["tier"].str.startswith("DTI")].sort_values("spearman_p").head(2)
t1_top = res_df[res_df["tier"].str.startswith("T1")].sort_values("spearman_p").head(2)
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))
for ax, (_, rr) in zip(axes.ravel(), pd.concat([dti_top, t1_top]).iterrows()):
    sc, ep = rr["struct_metric"], rr["endpoint"]
    sub = df[[sc, ep]].dropna()
    col = "#2b6cb0" if rr["tier"].startswith("DTI") else "#2f855a"
    ax.scatter(sub[sc], sub[ep], color=col, s=58, alpha=0.85, edgecolors="k", lw=0.6)
    coef = np.polyfit(sub[sc], sub[ep], 1)
    xs = np.linspace(sub[sc].min(), sub[sc].max(), 40)
    ax.plot(xs, np.polyval(coef, xs), "k--", lw=1.2)
    ax.set_xlabel(sc, fontsize=9.5)
    ax.set_ylabel(ep, fontsize=9.5)
    ax.set_title(
        f"[{rr['tier']}] n={int(rr['n'])}\nr={rr['pearson_r']:.3f} (p={rr['pearson_p']:.4f}) | ρ={rr['spearman_rho']:.3f} (p={rr['spearman_p']:.4f})",
        fontsize=9.5,
        fontweight="bold",
    )
fig.suptitle("Multimodal Structure–Function Coupling: DTI White Matter (n=18) & 3D T1 Reserve (n=34) vs fNIRS/Gait", fontsize=11.5, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig_v4_multimodal_structure_function.png", dpi=180)
plt.close(fig)

print("=== PRIMARY PRE-SPECIFIED MULTIMODAL TESTS (p < 0.15) ===")
prim = res_df[res_df["tier"].isin(["DTI_Primary", "T1_Primary"])].sort_values("spearman_p")
print(prim.head(12).to_string(index=False))

print("\n=== EXPLORATORY TRACT / REGION TOP 10 (by spearman_p) ===")
expl = res_df[res_df["tier"].isin(["DTI_Tract", "T1_Region"])].sort_values("spearman_p")
print(expl.head(10).to_string(index=False))

print("\n=== ATROPHY-ADJUSTED PARTIAL CORRELATIONS (Controlling for FPM GM logJ & ICV Scale) ===")
print(p_df.to_string(index=False))
