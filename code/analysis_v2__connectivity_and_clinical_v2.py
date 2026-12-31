from study_paths import configured_path
# -*- coding: utf-8 -*-
import itertools
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import coherence
from scipy.stats import ttest_1samp, wilcoxon, pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

base_root = Path(configured_path('PD_WORK_ROOT', 'analysis'))
v2_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v2'))
c_root = v2_root / "connectivity_clinical"
c_root.mkdir(parents=True, exist_ok=True)
fig_dir = v2_root / "figures"
fig_dir.mkdir(exist_ok=True)

ev = pd.read_csv(base_root / "events_conditions.csv")
act = pd.read_csv(v2_root / "activation_v2.csv")
updrs = pd.read_csv(configured_path('PD_FNIRS_ROOT', '分析数据/近红外_UPDRS匹配_37人.csv'))

FINE_ROIS = ["PFC_R", "PFC_L", "Motor_R", "Motor_L", "Parietal_R", "Parietal_L", "Occipital"]
PAIRS = list(itertools.combinations(FINE_ROIS, 2))  # 21 pairs


def finite_corr_z(a, b):
    if a.size < 10 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return np.nan, np.nan
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan, np.nan
    r = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(r):
        return np.nan, np.nan
    rc = max(min(r, 0.999999), -0.999999)
    return r, float(np.arctanh(rc))


def band_coherence(a, b, fs, lo=0.01, hi=0.10):
    if a.size < 64 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return np.nan
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    nperseg = min(256, len(a) // 2)
    f, Cxy = coherence(a, b, fs=fs, nperseg=nperseg)
    mk = (f >= lo) & (f <= hi)
    return float(np.nanmean(Cxy[mk])) if mk.any() else np.nan


# 1. Compute 7-ROI 21-pair FC and coherence
pair_rows = []
net_rows = []

for i, row in ev.iterrows():
    npz = np.load(v2_root / "roi_timeseries" / f"cond_{i:03d}.npz")
    fs = float(npz["fs"])
    ts = {k: npz[k].astype(float) for k in FINE_ROIS}

    z_map = {}
    coh_map = {}
    for a, b in PAIRS:
        r, z = finite_corr_z(ts[a], ts[b])
        coh = band_coherence(ts[a], ts[b], fs)
        z_map[(a, b)] = z
        coh_map[(a, b)] = coh
        pair_rows.append(
            {
                "row_idx": i,
                "subject": row["subject"],
                "ON/OFF": row["ON/OFF"],
                "posture": row["posture"],
                "task": row["task"],
                "roi_a": a,
                "roi_b": b,
                "pair": f"{a}-{b}",
                "pearson_r": round(r, 5) if np.isfinite(r) else np.nan,
                "fisher_z": round(z, 5) if np.isfinite(z) else np.nan,
                "coherence": round(coh, 5) if np.isfinite(coh) else np.nan,
            }
        )

    net_rows.append(
        {
            "row_idx": i,
            "subject": row["subject"],
            "ON/OFF": row["ON/OFF"],
            "posture": row["posture"],
            "task": row["task"],
            "FrontoMotor_Ipsi_z": float(np.nanmean([z_map[("PFC_L", "Motor_L")], z_map[("PFC_R", "Motor_R")]])),
            "FrontoMotor_Contra_z": float(np.nanmean([z_map[("PFC_L", "Motor_R")], z_map[("PFC_R", "Motor_L")]])),
            "InterHemi_Homologous_z": float(
                np.nanmean(
                    [
                        z_map[("PFC_R", "PFC_L")],
                        z_map[("Motor_R", "Motor_L")],
                        z_map[("Parietal_R", "Parietal_L")],
                    ]
                )
            ),
            "WholeNet_Mean_z": float(np.nanmean(list(z_map.values()))),
            "WholeNet_Mean_coh": float(np.nanmean(list(coh_map.values()))),
        }
    )

pair_df = pd.DataFrame(pair_rows)
net_df = pd.DataFrame(net_rows)
pair_df.to_csv(c_root / "connectivity_7roi_21pairs.csv", index=False, encoding="utf-8-sig")
net_df.to_csv(c_root / "connectivity_networks.csv", index=False, encoding="utf-8-sig")


def compute_contrasts(df_sub, col):
    piv = df_sub.pivot_table(index="subject", columns=["ON/OFF", "posture", "task"], values=col, aggfunc="mean")
    need = [
        ("OFF", "行走", "无任务"), ("OFF", "行走", "有任务"),
        ("OFF", "坐位", "无任务"), ("OFF", "坐位", "有任务"),
        ("ON", "行走", "无任务"), ("ON", "行走", "有任务"),
        ("ON", "坐位", "无任务"), ("ON", "坐位", "有任务"),
    ]
    piv = piv[need].dropna()
    walk_off = piv[("OFF", "行走", "有任务")] - piv[("OFF", "行走", "无任务")]
    walk_on = piv[("ON", "行走", "有任务")] - piv[("ON", "行走", "无任务")]
    sit_off = piv[("OFF", "坐位", "有任务")] - piv[("OFF", "坐位", "无任务")]
    sit_on = piv[("ON", "坐位", "有任务")] - piv[("ON", "坐位", "无任务")]
    return {
        "three_way": (sit_on - walk_on) - (sit_off - walk_off),
        "walk_dual_OFF": walk_off,
        "walk_dual_ON": walk_on,
        "ON_minus_OFF_walk_dual": walk_on - walk_off,
        "ON_minus_OFF_all": (
            (piv[("ON", "行走", "无任务")] + piv[("ON", "行走", "有任务")] + piv[("ON", "坐位", "无任务")] + piv[("ON", "坐位", "有任务")])
            - (piv[("OFF", "行走", "无任务")] + piv[("OFF", "行走", "有任务")] + piv[("OFF", "坐位", "无任务")] + piv[("OFF", "坐位", "有任务")])
        )
        / 4.0,
    }


def summarize_vec(vec):
    v = np.asarray(vec, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return dict(n=int(v.size), mean=np.nan, se=np.nan, t=np.nan, p_t=np.nan, p_wilcoxon=np.nan)
    tr = ttest_1samp(v, 0.0)
    wp = float(wilcoxon(v).pvalue) if np.any(v != 0) else 1.0
    return dict(
        n=int(v.size),
        mean=round(float(np.mean(v)), 5),
        se=round(float(np.std(v, ddof=1) / np.sqrt(v.size)), 5),
        t=round(float(tr.statistic), 4),
        p_t=round(float(tr.pvalue), 6),
        p_wilcoxon=round(wp, 6),
    )


# 2. Pairwise 21-edge stats (Fisher z & Coherence)
edge_stats = []
for metric in ["fisher_z", "coherence"]:
    for pair_name, grp in pair_df.groupby("pair", sort=False):
        ctrs = compute_contrasts(grp, metric)
        for cname, vec in ctrs.items():
            edge_stats.append({"metric": metric, "pair": pair_name, "contrast": cname, **summarize_vec(vec)})

edge_stats_df = pd.DataFrame(edge_stats)
edge_stats_df["q_bh_21"] = np.nan
for (metric, cname), idx in edge_stats_df.groupby(["metric", "contrast"]).groups.items():
    valid = edge_stats_df.loc[idx, "p_t"].notna()
    v_idx = edge_stats_df.loc[idx][valid].index
    if len(v_idx) > 0:
        edge_stats_df.loc[v_idx, "q_bh_21"] = np.round(
            multipletests(edge_stats_df.loc[v_idx, "p_t"], method="fdr_bh")[1], 6
        )
edge_stats_df.to_csv(c_root / "stats_connectivity_21pairs.csv", index=False, encoding="utf-8-sig")

# Network stats
net_cols = [
    "FrontoMotor_Ipsi_z",
    "FrontoMotor_Contra_z",
    "InterHemi_Homologous_z",
    "WholeNet_Mean_z",
    "WholeNet_Mean_coh",
]
net_stats = []
for col in net_cols:
    ctrs = compute_contrasts(net_df, col)
    for cname, vec in ctrs.items():
        net_stats.append({"metric": col, "contrast": cname, **summarize_vec(vec)})
net_stats_df = pd.DataFrame(net_stats)
net_stats_df.to_csv(c_root / "stats_networks.csv", index=False, encoding="utf-8-sig")

# 3. UPDRS-III Clinical Correlation (n=16 full matched + n=12 MDS-only sensitivity)
u_matched = updrs[updrs["最终表匹配"] == "是"].copy()
u_matched["subject"] = u_matched["患者"]
u_matched["updrs_off"] = pd.to_numeric(u_matched["关期总分"], errors="coerce")
u_matched["updrs_on"] = pd.to_numeric(u_matched["开期总分"], errors="coerce")
u_matched["updrs_delta"] = u_matched["updrs_off"] - u_matched["updrs_on"]
u_matched["updrs_improve_pct"] = (u_matched["updrs_delta"] / u_matched["updrs_off"]) * 100.0
u_matched["is_mds33"] = u_matched["关期评分版本"].astype(str).str.contains("MDS")

# Build subject-level fNIRS feature table
feat_dfs = []
for pipe in ["baseline_tddr", "tddr_cbsi"]:
    sub_a = act[(act["pipeline"] == pipe) & (act["window"] == "fixed_10_100s")]
    for roi in ["Global", "PFC", "Motor", "Parietal", "PFC_R", "Motor_L", "Motor_R"]:
        ctrs = compute_contrasts(sub_a, f"hbo_{roi}")
        tmp = pd.DataFrame(
            {
                "subject": ctrs["three_way"].index,
                f"{pipe}_{roi}_threeway": ctrs["three_way"].values,
                f"{pipe}_{roi}_walk_dual_OFF": ctrs["walk_dual_OFF"].values,
                f"{pipe}_{roi}_ON_minus_OFF_walk_dual": ctrs["ON_minus_OFF_walk_dual"].values,
            }
        )
        feat_dfs.append(tmp.set_index("subject"))

fnirs_feats = pd.concat(feat_dfs, axis=1).reset_index()
clin_merged = u_matched.merge(fnirs_feats, on="subject", how="inner")
clin_merged.to_csv(c_root / "clinical_updrs_fnirs_merged_n16.csv", index=False, encoding="utf-8-sig")

clin_rows = []
target_feats = [
    "baseline_tddr_Motor_threeway",
    "baseline_tddr_PFC_threeway",
    "baseline_tddr_Motor_L_threeway",
    "baseline_tddr_PFC_R_threeway",
    "baseline_tddr_Motor_walk_dual_OFF",
    "baseline_tddr_Motor_ON_minus_OFF_walk_dual",
    "tddr_cbsi_Motor_threeway",
    "tddr_cbsi_PFC_threeway",
    "tddr_cbsi_Motor_L_threeway",
    "tddr_cbsi_PFC_R_threeway",
    "tddr_cbsi_Motor_walk_dual_OFF",
    "tddr_cbsi_Motor_ON_minus_OFF_walk_dual",
]
for subset_name, sdf in [("all_matched_n16", clin_merged), ("mds33_only_n12", clin_merged[clin_merged["is_mds33"]])]:
    for clin_var in ["updrs_off", "updrs_improve_pct"]:
        for feat in target_feats:
            x = sdf[clin_var].to_numpy()
            y = sdf[feat].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            rp, pp = pearsonr(x[ok], y[ok])
            rs, ps = spearmanr(x[ok], y[ok])
            clin_rows.append(
                {
                    "subset": subset_name,
                    "n": int(ok.sum()),
                    "clinical_var": clin_var,
                    "fnirs_feature": feat,
                    "pearson_r": round(float(rp), 4),
                    "pearson_p": round(float(pp), 5),
                    "spearman_rho": round(float(rs), 4),
                    "spearman_p": round(float(ps), 5),
                }
            )
clin_stats_df = pd.DataFrame(clin_rows)
clin_stats_df.to_csv(c_root / "stats_clinical_updrs.csv", index=False, encoding="utf-8-sig")

# 4. Visualizations
# Fig 4: 7x7 Connectivity Matrix (Mean Fisher z + Three-way interaction t-stat)
mean_mat = np.eye(7) * np.nan
t_mat = np.eye(7) * np.nan
p_mat = np.ones((7, 7))
idx_map = {r: k for k, r in enumerate(FINE_ROIS)}
for (a, b) in PAIRS:
    pname = f"{a}-{b}"
    mval = pair_df[pair_df["pair"] == pname]["fisher_z"].mean()
    srow = edge_stats_df[(edge_stats_df["metric"] == "fisher_z") & (edge_stats_df["pair"] == pname) & (edge_stats_df["contrast"] == "three_way")].iloc[0]
    ia, ib = idx_map[a], idx_map[b]
    mean_mat[ia, ib] = mean_mat[ib, ia] = mval
    t_mat[ia, ib] = t_mat[ib, ia] = srow["t"]
    p_mat[ia, ib] = p_mat[ib, ia] = srow["p_t"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
im0 = axes[0].imshow(mean_mat, cmap="YlOrRd", vmin=0, vmax=1.5)
axes[0].set_title("Mean 7-ROI Connectivity (Fisher z, All 296 Conds)", fontsize=10.5, fontweight="bold")
im1 = axes[1].imshow(t_mat, cmap="RdBu_r", vmin=-3.0, vmax=3.0)
axes[1].set_title("3-Way Interaction (ON × Posture × Task) t-stat (* p<0.05)", fontsize=10.5, fontweight="bold")

for ax, mat, is_t in [(axes[0], mean_mat, False), (axes[1], t_mat, True)]:
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(FINE_ROIS, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(FINE_ROIS, fontsize=9)
    for r_i in range(7):
        for c_i in range(7):
            if r_i == c_i or not np.isfinite(mat[r_i, c_i]):
                continue
            star = "*" if (is_t and p_mat[r_i, c_i] < 0.05) else ""
            ax.text(c_i, r_i, f"{mat[r_i, c_i]:.2f}{star}", ha="center", va="center", fontsize=8)

fig.colorbar(im0, ax=axes[0], shrink=0.82, label="Fisher z")
fig.colorbar(im1, ax=axes[1], shrink=0.82, label="t-statistic")
fig.tight_layout()
fig.savefig(fig_dir / "fig4_7roi_connectivity_matrix.png", dpi=180)
plt.close(fig)

# Fig 5: UPDRS clinical scatter plots (n=16)
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
plots = [
    ("updrs_improve_pct", "tddr_cbsi_Motor_threeway", "Levodopa Improvement (%)", "Motor 3-Way HbO (CBSI, µM)"),
    ("updrs_improve_pct", "tddr_cbsi_PFC_threeway", "Levodopa Improvement (%)", "PFC 3-Way HbO (CBSI, µM)"),
    ("updrs_off", "tddr_cbsi_Motor_threeway", "OFF-State UPDRS-III Total", "Motor 3-Way HbO (CBSI, µM)"),
    ("updrs_improve_pct", "tddr_cbsi_Motor_ON_minus_OFF_walk_dual", "Levodopa Improvement (%)", "ON−OFF Walk Dual-Task Motor HbO (CBSI)"),
]
for ax, (xv, yv, xl, yl) in zip(axes.ravel(), plots):
    for is_mds, lbl, col, mk in [(True, "MDS-UPDRS III (n=12)", "#2b6cb0", "o"), (False, "UPDRS-III 27-item (n=4)", "#dd6b20", "^")]:
        sub = clin_merged[clin_merged["is_mds33"] == is_mds]
        ax.scatter(sub[xv], sub[yv], label=lbl, color=col, marker=mk, s=55, alpha=0.85, edgecolors="k", lw=0.5)
    x = clin_merged[xv].to_numpy()
    y = clin_merged[yv].to_numpy()
    rs, ps = spearmanr(x, y)
    rp, pp = pearsonr(x, y)
    coef = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 40)
    ax.plot(xs, np.polyval(coef, xs), "k--", lw=1.1, alpha=0.7)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(f"Spearman ρ={rs:.3f} (p={ps:.3f}) | Pearson r={rp:.3f} (p={pp:.3f})", fontsize=9.5)
    ax.legend(fontsize=8)
fig.suptitle("Exploratory Clinical Correlation: UPDRS-III vs fNIRS Hemodynamic Modulation (n=16)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "fig5_updrs_clinical_correlations.png", dpi=180)
plt.close(fig)

print("=== NETWORK STATS (three_way & ON_minus_OFF_all) ===")
print(net_stats_df[net_stats_df["contrast"].isin(["three_way", "ON_minus_OFF_all", "walk_dual_OFF"])].to_string(index=False))

print("\n=== TOP 21-PAIR EDGES (p_t < 0.05, any contrast) ===")
top_e = edge_stats_df[edge_stats_df["p_t"] < 0.05].sort_values("p_t")
print(top_e[["metric", "pair", "contrast", "mean", "t", "p_t", "q_bh_21"]].head(15).to_string(index=False))

print("\n=== CLINICAL UPDRS CORRELATIONS (all_matched_n16, sorted by spearman_p) ===")
print(clin_stats_df[clin_stats_df["subset"] == "all_matched_n16"].sort_values("spearman_p").head(12).to_string(index=False))
