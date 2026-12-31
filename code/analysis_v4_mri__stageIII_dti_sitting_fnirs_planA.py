"""
Plan A: Hypothesis-Driven Anatomical DTI x Sitting-State fNIRS Structure-Function Coupling (n=18)
=================================================================================================
Strictly 3 pre-specified anatomical families (using motion- & bvec-corrected 60-dir DTI, n=18):
  Family 1 (Callosal): Corpus Callosum (FA/MD) <-> Sitting-Rest Homotopic Inter-Hemispheric fNIRS FC
  Family 2 (SLF Association): SLF (FA/MD) <-> Sitting Ipsilateral Fronto-Parietal/Fronto-Motor FC & Sitting Task Activation
  Family 3 (Motor-Striato-Thalamic): CST / CorticoStriatal / Corticothalamic (FA/MD) <-> Sitting Motor ON Task Activation & Sitting Desynchronization
  Benchmark: Same-18 Cross-Modal Comparison against 3T rs-fMRI BOLD subcortical/cortical FC.
"""
from study_paths import configured_path
import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = configured_path('PD_WORK_ROOT', 'analysis_v4_mri/phase3_dti_sitting')
os.makedirs(OUT_DIR, exist_ok=True)

dti = pd.read_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/dti_motion_corrected_18.csv'))
# Compute bilateral means for CorticoStriatal & Corticothalamic if not already present
for tract in ["CorticoStriatal", "Corticothalamic"]:
    for m in ["FA", "MD"]:
        col = f"{m}_mc_{tract}"
        if col not in dti.columns:
            dti[col] = dti[[f"{m}_mc_{tract}_L", f"{m}_mc_{tract}_R"]].mean(axis=1)

bold = pd.read_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/bold_subcortical_fc_18.csv'))
mri_t1 = pd.read_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/mri_dti_t1_features.csv'))[["subject", "T1_log_affine_scale"]]
act = pd.read_csv(configured_path('PD_WORK_ROOT', 'analysis_v2/activation_v2.csv'))
c21 = pd.read_csv(configured_path('PD_WORK_ROOT', 'analysis_v2/connectivity_clinical/connectivity_7roi_21pairs.csv'))
cnet = pd.read_csv(configured_path('PD_WORK_ROOT', 'analysis_v2/connectivity_clinical/connectivity_networks.csv'))

# ------------------------------------------------------------------
# 1. Extract Sitting-State Fine fNIRS Features per Subject (all 37 -> subset 18)
# ------------------------------------------------------------------
# 1a. Sitting Activation (tddr_cbsi, fixed_10_100s): Sit Task - Sit No-Task
act_sit = act[(act["pipeline"] == "tddr_cbsi") & (act["window"] == "fixed_10_100s") & (act["posture"] == "坐位")].copy()
sit_act_rows = []
for subj, g in act_sit.groupby("subject"):
    row = {"subject": subj}
    for roi in ["Global", "PFC", "Motor", "Parietal", "PFC_L", "PFC_R", "Motor_L", "Motor_R", "Parietal_L", "Parietal_R"]:
        col = f"hbo_{roi}"
        if col not in g.columns:
            continue
        vals = {}
        for med in ["OFF", "ON"]:
            v_task = g[(g["ON/OFF"] == med) & (g["task"] == "有任务")][col].values
            v_rest = g[(g["ON/OFF"] == med) & (g["task"] == "无任务")][col].values
            if len(v_task) == 1 and len(v_rest) == 1:
                vals[med] = float(v_task[0] - v_rest[0])
            else:
                vals[med] = np.nan
        row[f"SitTask_{roi}_OFF"] = vals["OFF"]
        row[f"SitTask_{roi}_ON"] = vals["ON"]
        row[f"SitTask_{roi}_ON_minus_OFF"] = vals["ON"] - vals["OFF"]
    sit_act_rows.append(row)
df_sit_act = pd.DataFrame(sit_act_rows)

# 1b. Sitting Resting-State (Sit No-Task) Connectivity: Network & Specific Anatomical Edges
cnet_sit_rest = cnet[(cnet["posture"] == "坐位") & (cnet["task"] == "无任务")].copy()
c21_sit_rest = c21[(c21["posture"] == "坐位") & (c21["task"] == "无任务")].copy()

def norm_pair(a, b):
    return tuple(sorted([a, b]))

c21_sit_rest["epair"] = [norm_pair(a, b) for a, b in zip(c21_sit_rest["roi_a"], c21_sit_rest["roi_b"])]

sit_fc_rows = []
for subj, g_net in cnet_sit_rest.groupby("subject"):
    row = {"subject": subj}
    for metric, alias in [("InterHemi_Homologous_z", "Homotopic_z"),
                          ("FrontoMotor_Ipsi_z", "FrontoMotor_Ipsi_z"),
                          ("WholeNet_Mean_z", "WholeNet_z"),
                          ("WholeNet_Mean_coh", "WholeNet_coh")]:
        v_off = g_net[g_net["ON/OFF"] == "OFF"][metric].values
        v_on = g_net[g_net["ON/OFF"] == "ON"][metric].values
        off_v = float(v_off[0]) if len(v_off) == 1 else np.nan
        on_v = float(v_on[0]) if len(v_on) == 1 else np.nan
        row[f"SitRest_{alias}_OFF"] = off_v
        row[f"SitRest_{alias}_ON"] = on_v
        row[f"SitRest_{alias}_Mean"] = np.nanmean([off_v, on_v])
        row[f"SitRest_{alias}_ON_minus_OFF"] = on_v - off_v

    g_e = c21_sit_rest[c21_sit_rest["subject"] == subj]
    edge_defs = {
        "PFC_RL": [norm_pair("PFC_R", "PFC_L")],
        "Motor_RL": [norm_pair("Motor_R", "Motor_L")],
        "Parietal_RL": [norm_pair("Parietal_R", "Parietal_L")],
        "Ipsi_FP": [norm_pair("PFC_L", "Parietal_L"), norm_pair("PFC_R", "Parietal_R")],
        "Ipsi_FM": [norm_pair("PFC_L", "Motor_L"), norm_pair("PFC_R", "Motor_R")],
        "Ipsi_MP": [norm_pair("Motor_L", "Parietal_L"), norm_pair("Motor_R", "Parietal_R")],
        "PFC_L_Parietal_L": [norm_pair("PFC_L", "Parietal_L")],
        "PFC_R_Parietal_R": [norm_pair("PFC_R", "Parietal_R")],
    }
    for ename, epairs in edge_defs.items():
        sub_e = g_e[g_e["epair"].isin(epairs)]
        for col_m, tag in [("fisher_z", "z"), ("coherence", "coh")]:
            v_off = sub_e[sub_e["ON/OFF"] == "OFF"][col_m].mean()
            v_on = sub_e[sub_e["ON/OFF"] == "ON"][col_m].mean()
            row[f"SitRest_{ename}_{tag}_Mean"] = np.nanmean([v_off, v_on])
            row[f"SitRest_{ename}_{tag}_OFF"] = v_off
            row[f"SitRest_{ename}_{tag}_ON"] = v_on
            row[f"SitRest_{ename}_{tag}_ON_minus_OFF"] = v_on - v_off
    sit_fc_rows.append(row)
df_sit_fc = pd.DataFrame(sit_fc_rows)

# Merge all for the 18 DTI subjects
df = dti.merge(df_sit_act, on="subject", how="left").merge(df_sit_fc, on="subject", how="left")
df = df.merge(bold[["subject", "BOLD_PFC_Motor", "BOLD_Striatum_PFC", "BOLD_Striatum_Motor", "BOLD_Striatum_Parietal", "BOLD_GP_Motor"]], on="subject", how="left")
df = df.merge(mri_t1, on="subject", how="left")
df.to_csv(os.path.join(OUT_DIR, "dti_sitting_fnirs_merged_18.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------
# 2. Strictly Pre-Specified 3 Anatomical Families
# ------------------------------------------------------------------
families = {
    "F1_Callosal_Homotopic": [
        ("FA_mc_CC", "SitRest_Homotopic_z_Mean"),
        ("MD_mc_CC", "SitRest_Homotopic_z_Mean"),
        ("FA_mc_CC", "SitRest_Homotopic_z_ON_minus_OFF"),
        ("MD_mc_CC", "SitRest_Homotopic_z_ON_minus_OFF"),
        ("FA_mc_CC", "SitRest_PFC_RL_z_Mean"),
        ("MD_mc_CC", "SitRest_PFC_RL_z_Mean"),
        ("FA_mc_CC", "SitRest_Motor_RL_z_Mean"),
        ("MD_mc_CC", "SitRest_Motor_RL_z_Mean"),
        ("FA_mc_CC", "SitRest_Parietal_RL_z_Mean"),
        ("MD_mc_CC", "SitRest_Parietal_RL_z_Mean"),
        ("FA_mc_CC", "SitRest_Motor_RL_coh_Mean"),
        ("MD_mc_CC", "SitRest_Motor_RL_coh_Mean"),
    ],
    "F2_SLF_FrontoParietal": [
        ("FA_mc_SLF", "SitRest_Ipsi_FP_z_Mean"),
        ("MD_mc_SLF", "SitRest_Ipsi_FP_z_Mean"),
        ("FA_mc_SLF", "SitRest_FrontoMotor_Ipsi_z_Mean"),
        ("MD_mc_SLF", "SitRest_FrontoMotor_Ipsi_z_Mean"),
        ("FA_mc_SLF", "SitRest_Ipsi_FP_coh_Mean"),
        ("MD_mc_SLF", "SitRest_Ipsi_FP_coh_Mean"),
        ("FA_mc_SLF", "SitTask_PFC_ON"),
        ("MD_mc_SLF", "SitTask_PFC_ON"),
        ("FA_mc_SLF", "SitTask_PFC_ON_minus_OFF"),
        ("MD_mc_SLF", "SitTask_PFC_ON_minus_OFF"),
        ("FA_mc_SLF", "SitTask_Parietal_ON"),
        ("MD_mc_SLF", "SitTask_Parietal_ON"),
        ("FA_mc_SLF", "SitTask_Parietal_ON_minus_OFF"),
        ("MD_mc_SLF", "SitTask_Parietal_ON_minus_OFF"),
    ],
    "F3_Motor_StriatoThalamic": [
        ("FA_mc_CST", "SitTask_Motor_ON"),
        ("MD_mc_CST", "SitTask_Motor_ON"),
        ("FA_mc_CST", "SitTask_Motor_ON_minus_OFF"),
        ("MD_mc_CST", "SitTask_Motor_ON_minus_OFF"),
        ("FA_mc_CorticoStriatal", "SitTask_Motor_ON"),
        ("MD_mc_CorticoStriatal", "SitTask_Motor_ON"),
        ("FA_mc_CorticoStriatal", "SitTask_Motor_ON_minus_OFF"),
        ("MD_mc_CorticoStriatal", "SitTask_Motor_ON_minus_OFF"),
        ("FA_mc_Corticothalamic", "SitTask_Motor_ON"),
        ("MD_mc_Corticothalamic", "SitTask_Motor_ON"),
        ("FA_mc_CorticoStriatal", "SitRest_WholeNet_coh_ON_minus_OFF"),
        ("MD_mc_CorticoStriatal", "SitRest_WholeNet_coh_ON_minus_OFF"),
        ("FA_mc_Corticothalamic", "SitRest_WholeNet_coh_ON_minus_OFF"),
        ("MD_mc_Corticothalamic", "SitRest_WholeNet_coh_ON_minus_OFF"),
    ],
    "Benchmark_DTI_vs_BOLD": [
        ("FA_mc_SLF", "BOLD_PFC_Motor"),
        ("MD_mc_SLF", "BOLD_PFC_Motor"),
        ("FA_mc_CorticoStriatal", "BOLD_Striatum_PFC"),
        ("MD_mc_CorticoStriatal", "BOLD_Striatum_PFC"),
        ("FA_mc_CorticoStriatal", "BOLD_Striatum_Motor"),
        ("MD_mc_CorticoStriatal", "BOLD_Striatum_Motor"),
        ("FA_mc_CST", "BOLD_GP_Motor"),
        ("MD_mc_CST", "BOLD_GP_Motor"),
    ],
}

all_rows = []
for fam, pairs in families.items():
    f_rows = []
    for dcol, fcol in pairs:
        sub = df[[dcol, fcol, "T1_log_affine_scale"]].dropna()
        n = len(sub)
        r, pr = stats.pearsonr(sub[dcol], sub[fcol])
        rho, prho = stats.spearmanr(sub[dcol], sub[fcol])
        # ICV-adjusted partial Spearman with exact df = n - 2 - 1
        X = np.column_stack([np.ones(n), stats.rankdata(sub["T1_log_affine_scale"])])
        rx = stats.rankdata(sub[dcol]) - X @ np.linalg.lstsq(X, stats.rankdata(sub[dcol]), rcond=None)[0]
        ry = stats.rankdata(sub[fcol]) - X @ np.linalg.lstsq(X, stats.rankdata(sub[fcol]), rcond=None)[0]
        rho_icv = float(np.corrcoef(rx, ry)[0, 1])
        df_dof = n - 3
        t_icv = rho_icv * np.sqrt(df_dof / max(1e-12, 1.0 - rho_icv ** 2))
        prho_icv = float(2.0 * stats.t.sf(abs(t_icv), df_dof))
        f_rows.append({
            "family": fam, "dti_metric": dcol, "fnirs_or_bold_metric": fcol, "n": n,
            "pearson_r": round(r, 4), "pearson_p": round(pr, 5),
            "spearman_rho": round(rho, 4), "spearman_p": round(prho, 5),
            "icv_adj_rho": round(rho_icv, 4), "icv_adj_p": round(prho_icv, 5),
        })
    fdf = pd.DataFrame(f_rows)
    fdf["q_bh_family_pearson"] = np.round(multipletests(fdf["pearson_p"], method="fdr_bh")[1], 5)
    fdf["q_bh_family_spearman"] = np.round(multipletests(fdf["spearman_p"], method="fdr_bh")[1], 5)
    fdf["q_bh_family_icv_adj"] = np.round(multipletests(fdf["icv_adj_p"], method="fdr_bh")[1], 5)
    all_rows.append(fdf)

res = pd.concat(all_rows, ignore_index=True)
# Also compute pooled BH-FDR across all 40 DTI-fNIRS primary tests (excluding Benchmark_DTI_vs_BOLD)
m_fnirs = res["family"] != "Benchmark_DTI_vs_BOLD"
res.loc[m_fnirs, "q_bh_all40_spearman"] = np.round(multipletests(res.loc[m_fnirs, "spearman_p"], method="fdr_bh")[1], 5)
res.loc[m_fnirs, "q_bh_all40_icv_adj"] = np.round(multipletests(res.loc[m_fnirs, "icv_adj_p"], method="fdr_bh")[1], 5)
res.to_csv(os.path.join(OUT_DIR, "stats_dti_sitting_fnirs_planA.csv"), index=False, encoding="utf-8-sig")
res.to_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/stats_dti_sitting_fnirs_planA.csv'), index=False, encoding="utf-8-sig")

print("=== PLAN A: DTI x SITTING fNIRS RESULTS (p < 0.10 in Pearson or Spearman) ===")
sig = res[(res["pearson_p"] < 0.10) | (res["spearman_p"] < 0.10)].sort_values(["family", "spearman_p"])
if len(sig) == 0:
    print("No pairs reached p < 0.10.")
else:
    print(sig[["family", "dti_metric", "fnirs_or_bold_metric", "n", "pearson_r", "pearson_p", "spearman_rho", "spearman_p", "q_bh_family_spearman", "icv_adj_rho", "icv_adj_p"]].to_string(index=False))

print("\n=== TOP 3 PER FAMILY (sorted by spearman_p) ===")
for fam, g in res.groupby("family"):
    print(f"\n--- {fam} ---")
    print(g.sort_values("spearman_p").head(4)[["dti_metric", "fnirs_or_bold_metric", "pearson_r", "pearson_p", "spearman_rho", "spearman_p", "q_bh_family_spearman"]].to_string(index=False))
