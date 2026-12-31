from study_paths import configured_path
# -*- coding: utf-8 -*-
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, pearsonr, spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

v3_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v3_deep'))
b_root = v3_root / "moduleB_gait_nei"
fig_dir = v3_root / "figures"

# 1. Load existing 16 matched UPDRS-III records
u_old = pd.read_csv(configured_path('PD_FNIRS_ROOT', '分析数据/近红外_UPDRS匹配_37人.csv'))
u16 = u_old[u_old["最终表匹配"] == "是"].copy()

records = []
for _, r in u16.iterrows():
    ver = "MDS33" if "MDS" in str(r["关期评分版本"]) else "UPDRS27"
    records.append(
        {
            "subject": r["患者"],
            "updrs_off": float(r["关期总分"]),
            "updrs_on": float(r["开期总分"]),
            "version": ver,
            "source": "original_16",
        }
    )

# Historical recovery rows are supplied by the custodian as a controlled local CSV.
# Required columns: subject, updrs_off, updrs_on, version, source.
recovery_path = configured_path('PD_FNIRS_ROOT', '分析数据/UPDRS_legacy_recovery_private.csv')
recovery = pd.read_csv(recovery_path)
columns = ['subject', 'updrs_off', 'updrs_on', 'version', 'source']
records.extend(recovery[columns].to_dict('records'))

u_all = pd.DataFrame(records)
assert u_all["subject"].nunique() == 30
u_all["updrs_delta"] = u_all["updrs_off"] - u_all["updrs_on"]
u_all["updrs_imp_pct"] = (u_all["updrs_delta"] / u_all["updrs_off"]) * 100.0
u_all.to_csv(b_root / "updrs_complete_30_27paired.csv", index=False, encoding="utf-8-sig")

u27 = u_all.dropna(subset=["updrs_on"]).copy()
assert len(u27) == 27
tr = ttest_rel(u27["updrs_off"], u27["updrs_on"])
print(f"=== UPDATED UPDRS-III SUMMARY (n={len(u27)} paired OFF+ON; MDS33={(u27['version']=='MDS33').sum()}, UPDRS27={(u27['version']=='UPDRS27').sum()}) ===")
print(f"OFF: {u27['updrs_off'].mean():.1f} ± {u27['updrs_off'].std(ddof=1):.1f} (range {u27['updrs_off'].min():.0f}-{u27['updrs_off'].max():.0f})")
print(f"ON : {u27['updrs_on'].mean():.1f} ± {u27['updrs_on'].std(ddof=1):.1f} (range {u27['updrs_on'].min():.0f}-{u27['updrs_on'].max():.0f})")
print(f"Delta (OFF-ON): {u27['updrs_delta'].mean():.1f} ± {u27['updrs_delta'].std(ddof=1):.1f} (paired t={tr.statistic:.2f}, p={tr.pvalue:.2e})")
print(f"Improvement % : {u27['updrs_imp_pct'].mean():.1f}% ± {u27['updrs_imp_pct'].std(ddof=1):.1f}% (range {u27['updrs_imp_pct'].min():.1f}%-{u27['updrs_imp_pct'].max():.1f}%)")

# Merge with master_subject_v3.csv
m3 = pd.read_csv(b_root / "master_subject_v3.csv")
df = u_all.merge(m3, on="subject", how="inner")

metrics = [
    "baseline_tddr_PFC_threeway",
    "baseline_tddr_PFC_R_threeway",
    "baseline_tddr_Motor_threeway",
    "baseline_tddr_Motor_L_threeway",
    "baseline_tddr_Motor_walk_dual_OFF",
    "tddr_cbsi_PFC_threeway",
    "tddr_cbsi_PFC_R_threeway",
    "tddr_cbsi_Motor_threeway",
    "tddr_cbsi_Motor_L_threeway",
    "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF",
    "tddr_glm_Motor_TurnWalk_All4",
    "tddr_glm_PFC_TurnWalk_All4",
    "WholeNet_coh_ON_minus_OFF",
    "median_walk_lap_s_ON_minus_OFF_pct",
    "median_turn_dur_s_ON_minus_OFF_pct",
    "median_cycle_s_ON_minus_OFF_pct",
    "prolonged_turn_gt5s_pct_ON_minus_OFF",
]

corr_rows = []
for sub_lbl, sdf in [
    ("paired_n27", df.dropna(subset=["updrs_on"])),
    ("off_all_n30", df),
    ("mds33_n12", df[df["version"] == "MDS33"]),
    ("updrs27_n15", df[df["version"] == "UPDRS27"]),
]:
    uvs = ["updrs_off"] if sub_lbl == "off_all_n30" else ["updrs_off", "updrs_on", "updrs_imp_pct"]
    for uv in uvs:
        for mc in metrics:
            if mc not in sdf.columns:
                continue
            tmp = sdf[[uv, mc]].dropna()
            if len(tmp) < 10:
                continue
            rp, pp = pearsonr(tmp[uv], tmp[mc])
            rs, ps = spearmanr(tmp[uv], tmp[mc])
            corr_rows.append(
                {
                    "subset": sub_lbl,
                    "n": len(tmp),
                    "updrs_var": uv,
                    "metric": mc,
                    "pearson_r": round(float(rp), 4),
                    "pearson_p": round(float(pp), 5),
                    "spearman_rho": round(float(rs), 4),
                    "spearman_p": round(float(ps), 5),
                }
            )

cdf = pd.DataFrame(corr_rows).sort_values("spearman_p")
cdf.to_csv(b_root / "stats_clinical_updrs27_v3.csv", index=False, encoding="utf-8-sig")

print("\n=== PAIRED N=27 CORRELATIONS (p < 0.15) ===")
sub27 = cdf[(cdf["subset"] == "paired_n27") & ((cdf["pearson_p"] < 0.15) | (cdf["spearman_p"] < 0.15))]
print(sub27.to_string(index=False) if len(sub27) else "None with p < 0.15")

print("\n=== ALL SUBSETS TOP 12 BY SPEARMAN P ===")
print(cdf.head(12).to_string(index=False))

# Plot updated Fig B3 (n=27 UPDRS-III clinical validation)
df27 = df.dropna(subset=["updrs_on"]).copy()
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
panels = [
    ("updrs_imp_pct", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", "Levodopa UPDRS-III Improvement (%)", "Parietal Turn−Walk Restoration (ON−OFF, CBSI)"),
    ("updrs_on", "baseline_tddr_PFC_R_threeway", "ON-State UPDRS-III Total", "Right PFC (PFC_R) 3-Way Modulation (µM)"),
    ("updrs_imp_pct", "median_cycle_s_ON_minus_OFF_pct", "Levodopa UPDRS-III Improvement (%)", "Walk+Turn Cycle Time Change (ON−OFF %)"),
]
for ax, (xv, yv, xl, yl) in zip(axes, panels):
    sub = df27[[xv, yv, "version"]].dropna()
    for ver, col, mk in [("MDS33", "#2b6cb0", "o"), ("UPDRS27", "#dd6b20", "^")]:
        s2 = sub[sub["version"] == ver]
        ax.scatter(s2[xv], s2[yv], color=col, marker=mk, s=55, alpha=0.85, edgecolors="k", lw=0.6, label=f"{ver} (n={len(s2)})")
    rp, pp = pearsonr(sub[xv], sub[yv])
    rs, ps = spearmanr(sub[xv], sub[yv])
    coef = np.polyfit(sub[xv], sub[yv], 1)
    xs = np.linspace(sub[xv].min(), sub[xv].max(), 40)
    ax.plot(xs, np.polyval(coef, xs), "k--", lw=1.2)
    ax.set_xlabel(xl, fontsize=9)
    ax.set_ylabel(yl, fontsize=9)
    ax.set_title(f"n={len(sub)} | r={rp:.3f} (p={pp:.4f})\nρ={rs:.3f} (p={ps:.4f})", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=8)
fig.suptitle("Expanded Clinical Validation: UPDRS-III (n=27 Paired OFF/ON) vs Dynamic fNIRS & Gait", fontsize=11.5, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "fig_B3_updrs27_clinical_validation.png", dpi=180)
plt.close(fig)
