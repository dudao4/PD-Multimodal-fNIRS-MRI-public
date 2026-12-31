from study_paths import configured_path
# -*- coding: utf-8 -*-
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

out_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v2'))
fig_dir = out_root / "figures"
fig_dir.mkdir(exist_ok=True)

act = pd.read_csv(out_root / "activation_v2.csv")
ch_df = pd.read_csv(out_root / "channel_activation_v2.csv")
topo = pd.read_csv(out_root / "roi_channels_v2.csv")
ev_audit = pd.read_csv(out_root / "event_window_audit.csv")

MACRO_ROIS = ["PFC", "Motor", "Parietal", "Occipital"]
FINE_ROIS = ["PFC_R", "PFC_L", "Motor_R", "Motor_L", "Parietal_R", "Parietal_L", "Occipital"]
ALL_ROIS = ["Global"] + MACRO_ROIS + [r for r in FINE_ROIS if r != "Occipital"]

RNG = np.random.default_rng(42)


def bootstrap_ci(vals, n_boot=5000):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 3:
        return np.nan, np.nan
    idx = RNG.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def test_contrast_vec(vals):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    n = vals.size
    if n < 3:
        return dict(
            n=n,
            mean=np.nan,
            se=np.nan,
            t=np.nan,
            p_t=np.nan,
            dz=np.nan,
            p_wilcoxon=np.nan,
            ci_low=np.nan,
            ci_high=np.nan,
        )
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    se = sd / np.sqrt(n)
    t_res = ttest_1samp(vals, 0.0)
    dz = mean / sd if sd > 0 else np.nan
    try:
        w_p = float(wilcoxon(vals).pvalue) if np.any(vals != 0) else 1.0
    except Exception:
        w_p = np.nan
    ci_l, ci_h = bootstrap_ci(vals)
    return dict(
        n=int(n),
        mean=round(mean, 6),
        se=round(se, 6),
        t=round(float(t_res.statistic), 4),
        p_t=round(float(t_res.pvalue), 6),
        dz=round(float(dz), 4) if np.isfinite(dz) else np.nan,
        p_wilcoxon=round(w_p, 6) if np.isfinite(w_p) else np.nan,
        ci_low=round(ci_l, 6),
        ci_high=round(ci_h, 6),
    )


def compute_subject_contrasts(df_sub, col):
    piv = df_sub.pivot_table(
        index="subject", columns=["ON/OFF", "posture", "task"], values=col, aggfunc="mean"
    )
    need = [
        ("OFF", "行走", "无任务"),
        ("OFF", "行走", "有任务"),
        ("OFF", "坐位", "无任务"),
        ("OFF", "坐位", "有任务"),
        ("ON", "行走", "无任务"),
        ("ON", "行走", "有任务"),
        ("ON", "坐位", "无任务"),
        ("ON", "坐位", "有任务"),
    ]
    for c in need:
        if c not in piv.columns:
            return {}
    piv = piv[need].dropna()
    walk_off = piv[("OFF", "行走", "有任务")] - piv[("OFF", "行走", "无任务")]
    walk_on = piv[("ON", "行走", "有任务")] - piv[("ON", "行走", "无任务")]
    sit_off = piv[("OFF", "坐位", "有任务")] - piv[("OFF", "坐位", "无任务")]
    sit_on = piv[("ON", "坐位", "有任务")] - piv[("ON", "坐位", "无任务")]
    return {
        "three_way_ON_posture_task": (sit_on - walk_on) - (sit_off - walk_off),
        "walk_dual_OFF": walk_off,
        "walk_dual_ON": walk_on,
        "sit_task_OFF": sit_off,
        "sit_task_ON": sit_on,
        "OFF_sit_minus_walk_task": sit_off - walk_off,
        "ON_sit_minus_walk_task": sit_on - walk_on,
        "ON_minus_OFF_walk_dual": walk_on - walk_off,
        "ON_minus_OFF_sit_dual": sit_on - sit_off,
    }


# 1. Within-subject contrast statistics across all (pipeline, window)
stat_rows = []
for (pipe, win), grp in act.groupby(["pipeline", "window"], sort=False):
    for chrom in ["hbo", "hbr"]:
        for roi in ALL_ROIS:
            col = f"{chrom}_{roi}"
            if col not in grp.columns:
                continue
            ctrs = compute_subject_contrasts(grp, col)
            for cname, vec in ctrs.items():
                st = test_contrast_vec(vec.to_numpy())
                stat_rows.append(
                    {
                        "pipeline": pipe,
                        "window": win,
                        "chrom": chrom,
                        "roi": roi,
                        "contrast": cname,
                        **st,
                    }
                )

stats_df = pd.DataFrame(stat_rows)
stats_df["q_bh_macro"] = np.nan
stats_df["q_bh_fine"] = np.nan

for (pipe, win, chrom, cname), idx in stats_df.groupby(
    ["pipeline", "window", "chrom", "contrast"]
).groups.items():
    sub = stats_df.loc[idx]
    m_idx = sub[sub["roi"].isin(MACRO_ROIS)].index
    if len(m_idx) == len(MACRO_ROIS) and stats_df.loc[m_idx, "p_t"].notna().all():
        stats_df.loc[m_idx, "q_bh_macro"] = np.round(
            multipletests(stats_df.loc[m_idx, "p_t"], method="fdr_bh")[1], 6
        )
    f_idx = sub[sub["roi"].isin(FINE_ROIS)].index
    if len(f_idx) == len(FINE_ROIS) and stats_df.loc[f_idx, "p_t"].notna().all():
        stats_df.loc[f_idx, "q_bh_fine"] = np.round(
            multipletests(stats_df.loc[f_idx, "p_t"], method="fdr_bh")[1], 6
        )

stats_df.to_csv(out_root / "stats_within_subject_v2.csv", index=False, encoding="utf-8-sig")

# 2. 47-channel spatial statistics (good channels only)
ch_stat_rows = []
for pipe, pgrp in ch_df.groupby("pipeline", sort=False):
    for chrom, col in [("hbo", "hbo_uM"), ("hbr", "hbr_uM")]:
        good_sub = pgrp[pgrp["good_channel"] == True]
        for ch_id in sorted(topo["通道"].unique()):
            csub = good_sub[good_sub["channel"] == ch_id]
            ctrs = compute_subject_contrasts(csub, col)
            if "three_way_ON_posture_task" not in ctrs:
                continue
            st = test_contrast_vec(ctrs["three_way_ON_posture_task"].to_numpy())
            trow = topo[topo["通道"] == ch_id].iloc[0]
            ch_stat_rows.append(
                {
                    "pipeline": pipe,
                    "chrom": chrom,
                    "channel": int(ch_id),
                    "x_mid": float(trow["x_mid"]),
                    "y_mid": float(trow["y_mid"]),
                    "hemisphere": trow["hemisphere"],
                    "macro_roi": trow["macro_roi"],
                    "fine_roi": trow["fine_roi"],
                    **st,
                }
            )

ch_stats_df = pd.DataFrame(ch_stat_rows)
ch_stats_df["q_bh_47ch"] = np.nan
for (pipe, chrom), idx in ch_stats_df.groupby(["pipeline", "chrom"]).groups.items():
    valid = ch_stats_df.loc[idx, "p_t"].notna()
    v_idx = ch_stats_df.loc[idx][valid].index
    if len(v_idx) > 0:
        ch_stats_df.loc[v_idx, "q_bh_47ch"] = np.round(
            multipletests(ch_stats_df.loc[v_idx, "p_t"], method="fdr_bh")[1], 6
        )
ch_stats_df.to_csv(out_root / "stats_channels_v2.csv", index=False, encoding="utf-8-sig")

# 3. Cohort sensitivity checks on baseline_tddr + fixed_10_100s
base_act = act[(act["pipeline"] == "baseline_tddr") & (act["window"] == "fixed_10_100s")].copy()
vft_subs = set(base_act[base_act["recording_template"].isin(["VFT", "rest_8min"])]["subject"])
other_subs = set(base_act[base_act["is_other_protocol"] == True]["subject"])

cohorts = {
    "full_37": base_act,
    "exclude_vft_8_n29": base_act[~base_act["subject"].isin(vft_subs)],
    "exclude_other_proto_2_n35": base_act[~base_act["subject"].isin(other_subs)],
}
sens_rows = []
for cname, cdf in cohorts.items():
    for roi in ["Global", "PFC", "Motor", "Parietal", "Occipital", "PFC_R", "PFC_L", "Motor_R", "Motor_L"]:
        ctrs = compute_subject_contrasts(cdf, f"hbo_{roi}")
        st = test_contrast_vec(ctrs["three_way_ON_posture_task"].to_numpy())
        sens_rows.append({"cohort": cname, "roi": roi, **st})
sens_df = pd.DataFrame(sens_rows)
sens_df.to_csv(out_root / "sensitivity_cohort_v2.csv", index=False, encoding="utf-8-sig")

# 4. Visualizations
# Fig 1: 47-channel spatial topoplot (true anatomical orientation: Anterior/PFC at top, Posterior at bottom, Left on left, Right on right)
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
pipes_plot = [
    ("baseline_tddr", "Baseline TDDR (0.01-0.1 Hz)"),
    ("tddr_car", "TDDR + CAR (Spatial Median)"),
    ("tddr_cbsi", "TDDR + CBSI (Anti-corr)"),
]
vmax = 0.45
for ax, (pipe, title) in zip(axes, pipes_plot):
    sub = ch_stats_df[(ch_stats_df["pipeline"] == pipe) & (ch_stats_df["chrom"] == "hbo")]
    # Map radiological cap coordinates to neurological top-down view:
    # In cap photo: y=10 is Anterior(PFC), y=35 is Posterior(Occipital); x>20 is Left, x<20 is Right.
    # For standard top-down view (Nose UP, Left on LEFT, Right on RIGHT):
    # plot_x = 40 - x_mid (so x=29 Left -> 11 left; x=11 Right -> 29 right)
    # plot_y = 45 - y_mid (so y=10 PFC -> 35 top; y=35 Occipital -> 10 bottom)
    px = 40.0 - sub["x_mid"].to_numpy()
    py = 45.0 - sub["y_mid"].to_numpy()
    sc = ax.scatter(
        px,
        py,
        c=sub["mean"].to_numpy(),
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        s=260,
        edgecolors="black",
        linewidths=0.8,
        zorder=3,
    )
    for _, r in sub.iterrows():
        x_p = 40.0 - r["x_mid"]
        y_p = 45.0 - r["y_mid"]
        sig = "**" if (pd.notna(r["q_bh_47ch"]) and r["q_bh_47ch"] < 0.05) else ("*" if r["p_t"] < 0.05 else "")
        ax.text(x_p, y_p, f"{int(r['channel'])}{sig}", ha="center", va="center", fontsize=6.5, fontweight="bold" if sig else "normal", zorder=4)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(8, 32)
    ax.set_ylim(7, 38)
    ax.axvline(20, color="gray", ls="--", lw=0.7, alpha=0.6)
    ax.text(20, 37.2, "前 Anterior (PFC)", ha="center", va="top", fontsize=9, color="#333")
    ax.text(20, 7.6, "后 Posterior (Occipital)", ha="center", va="bottom", fontsize=9, color="#333")
    ax.text(8.6, 22.5, "左 L", ha="left", va="center", fontsize=9, color="#1f77b4", fontweight="bold")
    ax.text(31.4, 22.5, "右 R", ha="right", va="center", fontsize=9, color="#d62728", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

cbar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
cbar.set_label("HbO 3-way Interaction β (µM)", fontsize=10)
fig.suptitle("47-Channel HbO Three-Way Interaction (ON × Posture × Task) | * p<0.05, ** FDR q<0.05", fontsize=12, fontweight="bold")
fig.savefig(fig_dir / "fig1_47ch_topo_threeway.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# Fig 2: Condition means ± SEM for 4 orientation-corrected Macro ROIs
cond_order = [
    ("OFF", "行走", "无任务"),
    ("OFF", "行走", "有任务"),
    ("OFF", "坐位", "无任务"),
    ("OFF", "坐位", "有任务"),
    ("ON", "行走", "无任务"),
    ("ON", "行走", "有任务"),
    ("ON", "坐位", "无任务"),
    ("ON", "坐位", "有任务"),
]
labels = ["OFF-Walk", "OFF-Walk+T", "OFF-Sit", "OFF-Sit+T", "ON-Walk", "ON-Walk+T", "ON-Sit", "ON-Sit+T"]
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharey=True)
for ax, roi in zip(axes.ravel(), MACRO_ROIS):
    means, sems = [], []
    for tp, po, ta in cond_order:
        x = base_act[(base_act["ON/OFF"] == tp) & (base_act["posture"] == po) & (base_act["task"] == ta)][f"hbo_{roi}"].dropna()
        means.append(x.mean())
        sems.append(x.std(ddof=1) / np.sqrt(len(x)))
    ax.bar(range(8), means, yerr=sems, capsize=3, color=["#5c6b73"] * 4 + ["#d1495b"] * 4, edgecolor="black", lw=0.6)
    row_s = stats_df[
        (stats_df["pipeline"] == "baseline_tddr")
        & (stats_df["window"] == "fixed_10_100s")
        & (stats_df["chrom"] == "hbo")
        & (stats_df["roi"] == roi)
        & (stats_df["contrast"] == "three_way_ON_posture_task")
    ].iloc[0]
    ax.set_title(f"{roi} (3-way β={row_s['mean']:.3f}, p={row_s['p_t']:.4f}, q={row_s['q_bh_macro']:.4f})", fontsize=10)
    ax.set_xticks(range(8))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel("ΔHbO (µM)")
fig.suptitle("Orientation-Corrected Macro ROI HbO Condition Means (N=37, Strictly Balanced)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "fig2_macro_roi_conditions.png", dpi=180)
plt.close(fig)

# Fig 3: Denoising & Window Sensitivity Forest Plot
combos_plot = [
    ("baseline_tddr", "fixed_10_100s", "Baseline TDDR (10-100s)"),
    ("tddr_lp005", "fixed_10_100s", "TDDR 0.005-0.1 Hz"),
    ("tddr_car", "fixed_10_100s", "TDDR + CAR (Focal)"),
    ("tddr_cbsi", "fixed_10_100s", "TDDR + CBSI"),
    ("baseline_tddr", "onset_locked", "Onset-Locked (Marker)"),
    ("baseline_tddr", "early_10_55s", "Early Window (10-55s)"),
    ("baseline_tddr", "late_55_100s", "Late Window (55-100s)"),
]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.8), sharey=True)
y_pos = np.arange(len(combos_plot))
for ax, roi in zip(axes, MACRO_ROIS):
    for yi, (pipe, win, lbl) in enumerate(combos_plot):
        r = stats_df[
            (stats_df["pipeline"] == pipe)
            & (stats_df["window"] == win)
            & (stats_df["chrom"] == "hbo")
            & (stats_df["roi"] == roi)
            & (stats_df["contrast"] == "three_way_ON_posture_task")
        ].iloc[0]
        color = "#d1495b" if r["p_t"] < 0.05 else "#4a5568"
        ax.errorbar(
            r["mean"],
            yi,
            xerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
            fmt="o",
            color=color,
            capsize=3,
            lw=1.5,
        )
    ax.axvline(0, color="black", ls="--", lw=0.8)
    ax.set_title(roi, fontsize=11, fontweight="bold")
    ax.set_xlabel("3-way β (µM, 95% Boot CI)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[2] for c in combos_plot], fontsize=9)
    ax.invert_yaxis()
fig.suptitle("Sensitivity of HbO Three-Way Interaction Across Denoising Pipelines & Time Windows", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "fig3_denoising_window_sensitivity.png", dpi=180)
plt.close(fig)

# Print concise summary for verification
print("=== WALKING EVENT AUDIT ===")
w_aud = ev_audit[ev_audit["posture"] == "行走"]
print(
    f"Walking rows={len(w_aud)}, onset_locked_used={int(w_aud['onset_locked_used'].sum())}, "
    f"median_first_marker={w_aud['t_first_marker_s'].median():.1f}s"
)
print("\n=== HBO THREE-WAY INTERACTION (MACRO ROIS) ===")
m_view = stats_df[
    (stats_df["chrom"] == "hbo")
    & (stats_df["contrast"] == "three_way_ON_posture_task")
    & (stats_df["roi"].isin(["Global"] + MACRO_ROIS))
][["pipeline", "window", "roi", "mean", "t", "p_t", "q_bh_macro", "p_wilcoxon"]]
print(m_view.to_string(index=False))

print("\n=== HBO THREE-WAY INTERACTION (FINE HEMISPHERIC ROIS, baseline_tddr & tddr_car & tddr_cbsi) ===")
f_view = stats_df[
    (stats_df["chrom"] == "hbo")
    & (stats_df["window"] == "fixed_10_100s")
    & (stats_df["contrast"] == "three_way_ON_posture_task")
    & (stats_df["roi"].isin(FINE_ROIS))
    & (stats_df["pipeline"].isin(["baseline_tddr", "tddr_car", "tddr_cbsi"]))
][["pipeline", "roi", "mean", "t", "p_t", "q_bh_fine", "p_wilcoxon"]]
print(f_view.to_string(index=False))

print("\n=== COHORT SENSITIVITY (baseline_tddr, fixed_10_100s) ===")
print(sens_df[sens_df["roi"].isin(["Global", "PFC", "Motor", "Parietal", "Motor_L", "Motor_R"])][["cohort", "roi", "n", "mean", "p_t", "p_wilcoxon"]].to_string(index=False))

print("\n=== TOP CHANNELS (baseline_tddr, hbo, p < 0.05) ===")
top_ch = ch_stats_df[(ch_stats_df["pipeline"] == "baseline_tddr") & (ch_stats_df["chrom"] == "hbo") & (ch_stats_df["p_t"] < 0.05)].sort_values("p_t")
print(top_ch[["channel", "fine_roi", "mean", "t", "p_t", "q_bh_47ch"]].to_string(index=False))
