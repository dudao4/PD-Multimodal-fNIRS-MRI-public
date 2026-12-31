"""Recompute the archived harmonized clinical and structure correlation tables from packaged inputs."""
import subprocess, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import pearsonr, spearmanr, ttest_1samp, wilcoxon
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

V2_PKG = Path(__file__).resolve().parent.parent
T_V2 = V2_PKG / "tables"

# 1. Run standalone Mantel script (A6)


# Load repaired de-identified v2 tables
master = pd.read_csv(T_V2 / "master_subject_v3.csv")
updrs = pd.read_csv(T_V2 / "updrs_complete_37_paired.csv")
tbm = pd.read_csv(T_V2 / "mri_t1_tbm_physical_34.csv")
vbm = pd.read_csv(T_V2 / "vbm_modulated_gm_34.csv")
scd = pd.read_csv(T_V2 / "step2_individualized_scd_34x47.csv")
dti_mc = pd.read_csv(T_V2 / "dti_motion_corrected_18.csv")
act = pd.read_csv(T_V2 / "activation_v2.csv")
turn_stats = pd.read_csv(T_V2 / "stats_turn_glm_v3.csv")
turn_47 = pd.read_csv(T_V2 / "stats_turn_glm_47ch.csv")
mantel_v2 = pd.read_csv(T_V2 / "mantel_permutation_bold_fnirs.csv")
orient_v2 = pd.read_csv(T_V2 / "step0_orientation_test_47ch_bold.csv")

# Merge master dataframe on subject_id (PD01..PD37)
df = master.merge(updrs[["subject_id", "updrs_off", "updrs_on", "updrs_imp_abs", "updrs_imp_pct", "version"]], on="subject_id", how="left")
df = df.merge(tbm, on="subject_id", how="left", suffixes=("", "_tbm"))
df = df.merge(vbm.drop(columns=["mri_sub_id"], errors="ignore"), on="subject_id", how="left")
df = df.merge(scd[["subject_id", "SCD_Global_mm", "SCD_PFC_mm", "SCD_Motor_mm", "SCD_Parietal_mm", "SCD_Occipital_mm"]], on="subject_id", how="left")
df = df.merge(dti_mc.drop(columns=["sub_id"], errors="ignore"), on="subject_id", how="left")


def corr_pair(data, x, y):
    sub = data[[x, y]].dropna()
    n = len(sub)
    if n < 5:
        return n, np.nan, np.nan, np.nan, np.nan
    r, pr = pearsonr(sub[x], sub[y])
    rho, prho = spearmanr(sub[x], sub[y])
    return n, float(r), float(pr), float(rho), float(prho)


def partial_stats(data, x, y, covs):
    sub = data[[x, y] + covs].dropna()
    n = len(sub)
    X = np.column_stack([np.ones(n)] + [sub[c].values.astype(float) for c in covs])
    rank = int(np.linalg.matrix_rank(X))
    df_dof = n - rank - 1  # exact df = n - 2 - k when full column rank (rank = k + 1)
    assert df_dof == n - 2 - len(covs), f"Rank deficiency: rank={rank}, k={len(covs)}"
    rx = sub[x].values.astype(float) - X @ np.linalg.lstsq(X, sub[x].values.astype(float), rcond=None)[0]
    ry = sub[y].values.astype(float) - X @ np.linalg.lstsq(X, sub[y].values.astype(float), rcond=None)[0]
    r = float(np.corrcoef(rx, ry)[0, 1])
    t_r = r * np.sqrt(df_dof / max(1e-12, 1.0 - r ** 2))
    pr = float(2.0 * stats.t.sf(abs(t_r), df_dof))

    Xr = np.column_stack([np.ones(n)] + [pd.Series(sub[c].values).rank().values for c in covs])
    rxr = pd.Series(sub[x].values).rank().values - Xr @ np.linalg.lstsq(Xr, pd.Series(sub[x].values).rank().values, rcond=None)[0]
    ryr = pd.Series(sub[y].values).rank().values - Xr @ np.linalg.lstsq(Xr, pd.Series(sub[y].values).rank().values, rcond=None)[0]
    rho = float(np.corrcoef(rxr, ryr)[0, 1])
    t_rho = rho * np.sqrt(df_dof / max(1e-12, 1.0 - rho ** 2))
    prho = float(2.0 * stats.t.sf(abs(t_rho), df_dof))
    return n, df_dof, r, pr, rho, prho


# ==============================================================================
# 2. PHYSICAL TBM & MODULATED GM-DENSITY PROXY CORRELATIONS (A4, n=34)
# ==============================================================================
struct_cols = [
    "GM_density_proxy_Striatum_BG", "GM_density_proxy_PFC", "GM_density_proxy_Motor",
    "GM_density_proxy_Parietal", "GM_density_proxy_FPM_Composite",
    "GM_Striatum_BG_logJ_nl", "GM_PFC_logJ_nl", "GM_Motor_logJ_nl", "GM_FPM_Composite_logJ_nl",
]
fnirs_targets = [
    "tddr_cbsi_Motor_threeway", "tddr_cbsi_PFC_threeway", "tddr_cbsi_Parietal_threeway",
    "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", "WholeNet_coh_ON_minus_OFF", "updrs_imp_pct",
]
s_rows = []
for sc in struct_cols:
    for ft in fnirs_targets:
        n, r, pr, rho, prho = corr_pair(df, sc, ft)
        s_rows.append({
            "structural_feature": sc, "endpoint": ft, "n": n,
            "pearson_r": round(r, 4), "p_pearson": round(pr, 6),
            "spearman_rho": round(rho, 4), "p_spearman": round(prho, 6),
        })
s_df = pd.DataFrame(s_rows)
s_df["q_family_pearson"] = np.round(multipletests(s_df["p_pearson"], method="fdr_bh")[1], 6)
s_df["q_family_spearman"] = np.round(multipletests(s_df["p_spearman"], method="fdr_bh")[1], 6)
s_df.to_csv(T_V2 / "stats_t1_vbm_tbm_physical_v2.csv", index=False)

# ==============================================================================
clin_targets = [
    ("Parietal Turn-Walk ON-OFF (tddr_cbsi_glm, FIXED A5)", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF"),
    ("Motor Turn-Walk ON-OFF (tddr_cbsi_glm, FIXED A5)", "tddr_cbsi_glm_Motor_TurnWalk_ON_minus_OFF"),
    ("PFC Turn-Walk ON-OFF (tddr_cbsi_glm, FIXED A5)", "tddr_cbsi_glm_PFC_TurnWalk_ON_minus_OFF"),
    ("Occipital Turn-Walk ON-OFF (tddr_cbsi_glm, FIXED A5)", "tddr_cbsi_glm_Occipital_TurnWalk_ON_minus_OFF"),
    ("WholeNet Coherence ON-OFF", "WholeNet_coh_ON_minus_OFF"),
    ("PFC 3-way HbO (tddr_cbsi)", "tddr_cbsi_PFC_threeway"),
    ("Motor 3-way HbO (tddr_cbsi)", "tddr_cbsi_Motor_threeway"),
    ("Parietal 3-way HbO (tddr_cbsi)", "tddr_cbsi_Parietal_threeway"),
    ("Full-Cycle Duration % Change", "median_cycle_s_ON_minus_OFF_pct"),
    ("Straight-Walk Lap Duration % Change", "median_walk_lap_s_ON_minus_OFF_pct"),
    ("Prolonged >5s Turns ON-OFF", "prolonged_turn_gt5s_pct_ON_minus_OFF"),
]
c_rows = []
for clin_col in ["updrs_imp_pct", "updrs_imp_abs", "updrs_off", "updrs_on"]:
    for lbl, col in clin_targets:
        if col not in df.columns:
            continue
        n, r, pr, rho, prho = corr_pair(df, clin_col, col)
        c_rows.append({
            "clinical_var": clin_col, "endpoint_label": lbl, "endpoint_col": col, "n": n,
            "pearson_r": round(r, 4), "p_pearson": round(pr, 6),
            "spearman_rho": round(rho, 4), "p_spearman": round(prho, 6),
        })
c_df = pd.DataFrame(c_rows)
c_df["q_family_spearman"] = np.round(multipletests(c_df["p_spearman"], method="fdr_bh")[1], 6)
c_df["q_family_pearson"] = np.round(multipletests(c_df["p_pearson"], method="fdr_bh")[1], 6)
c_df.to_csv(T_V2 / "updated_clinical_correlations.csv", index=False)
c_df.to_csv(V2_PKG / "updrs_updater" / "updated_outputs" / "updated_clinical_correlations.csv", index=False)

# ==============================================================================
# 5. FIXED A3 SCD & FIXED A4 PHYSICAL-TBM PARTIAL CORRELATIONS (exact df = n - 2 - k)
# ==============================================================================
scd_direct_rows = []
for sc, fc in [
    ("SCD_PFC_mm", "tddr_cbsi_PFC_threeway"),
    ("SCD_Motor_mm", "tddr_cbsi_Motor_threeway"),
    ("SCD_Parietal_mm", "tddr_cbsi_Parietal_threeway"),
    ("SCD_Parietal_mm", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF"),
    ("SCD_Global_mm", "WholeNet_coh_ON_minus_OFF"),
]:
    n, r, pr, rho, prho = corr_pair(df, sc, fc)
    scd_direct_rows.append({"scd_col": sc, "fnirs_col": fc, "n": n, "r": round(r, 4), "p_r": round(pr, 5), "rho": round(rho, 4), "p_rho": round(prho, 5)})
pd.DataFrame(scd_direct_rows).to_csv(T_V2 / "step2_scd_direct_checks_v2.csv", index=False)

part_specs = [
    ("UPDRS_imp% vs Parietal Turn-Walk (ctrl Phys-TBM + GlobalAffine)", "updrs_imp_pct", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", ["GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]),
    ("UPDRS_imp% vs Parietal Turn-Walk (ctrl SCD_Parietal)", "updrs_imp_pct", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", ["SCD_Parietal_mm"]),
    ("UPDRS_imp% vs Parietal Turn-Walk (ctrl SCD_Parietal + Phys-TBM + GlobalAffine)", "updrs_imp_pct", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", ["SCD_Parietal_mm", "GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]),
    ("Walk Speedup% vs PFC 3-way (ctrl SCD_PFC)", "median_walk_lap_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", ["SCD_PFC_mm"]),
    ("Cycle Speedup% vs PFC 3-way (ctrl Phys-TBM + GlobalAffine)", "median_cycle_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", ["GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]),
    ("Cycle Speedup% vs PFC 3-way (ctrl SCD_PFC + Phys-TBM + GlobalAffine)", "median_cycle_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", ["SCD_PFC_mm", "GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]),
    ("UPDRS_imp% vs WholeNet_coh ON-OFF (ctrl SCD_Global)", "updrs_imp_pct", "WholeNet_coh_ON_minus_OFF", ["SCD_Global_mm"]),
    ("UPDRS_imp% vs WholeNet_coh ON-OFF (ctrl SCD_Global + Phys-TBM + GlobalAffine)", "updrs_imp_pct", "WholeNet_coh_ON_minus_OFF", ["SCD_Global_mm", "GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]),
]
p_rows = []
for lbl, x, y, covs in part_specs:
    n, df_dof, r, pr, rho, prho = partial_stats(df, x, y, covs)
    p_rows.append({
        "pair": lbl, "n": n, "k_covs": len(covs), "df": df_dof,
        "partial_r": round(r, 4), "p_r": round(pr, 5),
        "partial_rho": round(rho, 4), "p_rho": round(prho, 5),
    })
p_df = pd.DataFrame(p_rows)
p_df.to_csv(T_V2 / "step2_scd_adjusted_partial_stats.csv", index=False)
p_df.to_csv(T_V2 / "stats_atrophy_adjusted_partial.csv", index=False)

# ==============================================================================
