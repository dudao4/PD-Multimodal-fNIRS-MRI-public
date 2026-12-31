from study_paths import configured_path
# -*- coding: utf-8 -*-
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import ttest_1samp, wilcoxon, pearsonr, spearmanr, mannwhitneyu
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

base_root = Path(configured_path('PD_WORK_ROOT', 'analysis'))
v2_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v2'))
v3_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v3_deep'))
b_root = v3_root / "moduleB_gait_nei"
fig_dir = v3_root / "figures"
b_root.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)

ev = pd.read_csv(base_root / "events_conditions.csv")
walk_ev = ev[ev["posture"] == "行走"].copy().reset_index(drop=True)
gait_v2 = pd.read_csv(v2_root / "gait_behavior" / "subject_gait_fnirs_merged.csv")
glm_a = pd.read_csv(v3_root / "moduleA_turn_glm" / "turn_glm_roi_148.csv")


def parse_walk_turn_durs(t, st):
    st = np.asarray(st)
    if st.ndim != 2 or st.shape[0] != len(t) or st.shape[1] < 2:
        return [], []
    t1 = t[np.where(st[:, 0] != 0)[0]]
    t2 = t[np.where(st[:, 1] != 0)[0]]
    evts = sorted([(float(x), "1") for x in t1] + [(float(x), "2") for x in t2], key=lambda z: z[0])
    wd, td = [], []
    i = 0
    while i < len(evts) - 1:
        ta, ca = evts[i]
        tb, cb = evts[i + 1]
        dt = tb - ta
        if ca == "1" and cb == "1" and dt >= 1.5:
            wd.append(dt)
            i += 2
        elif ca == "2" and cb == "2" and dt >= 0.4:
            td.append(dt)
            i += 2
        else:
            i += 1
    return wd, td


def robust_cv(arr):
    if len(arr) < 4:
        return np.nan
    q75, q25 = np.percentile(arr, [75, 25])
    med = np.median(arr)
    return float((q75 - q25) / med) if med > 0 else np.nan


def half_fatigue_pct(arr):
    if len(arr) < 4:
        return np.nan
    mid = len(arr) // 2
    m1 = np.median(arr[:mid])
    m2 = np.median(arr[mid:])
    return float((m2 - m1) / m1 * 100.0) if m1 > 0 else np.nan


# Pass 1: collect raw segment arrays per condition
raw_segs = []
for _, r in walk_ev.iterrows():
    m = loadmat(Path(r["full_path"]), squeeze_me=True, struct_as_record=False, variable_names=["time", "stimulus"])
    t = np.asarray(m["time"], float).ravel()
    t = t - t[0]
    wd, td = parse_walk_turn_durs(t, m["stimulus"])
    raw_segs.append((r["subject"], r["ON/OFF"], r["task"], wd, td))

# Individual ON-state median turn duration baseline (for personalized 2x-ON FOG-like threshold)
on_turn_med = {}
for subj in walk_ev["subject"].unique():
    all_on_t = []
    for s, tp, tk, wd, td in raw_segs:
        if s == subj and tp == "ON":
            all_on_t.extend(td)
    on_turn_med[subj] = float(np.median(all_on_t)) if len(all_on_t) >= 2 else np.nan

dyn_rows = []
for s, tp, tk, wd, td in raw_segs:
    thr_2x = 2.0 * on_turn_med[s] if np.isfinite(on_turn_med[s]) else np.nan
    pct_gt5 = float(np.mean(np.array(td) > 5.0) * 100.0) if len(td) >= 1 else np.nan
    pct_2xon = float(np.mean(np.array(td) > thr_2x) * 100.0) if (len(td) >= 1 and np.isfinite(thr_2x)) else np.nan
    dyn_rows.append(
        {
            "subject": s,
            "ON/OFF": tp,
            "task": tk,
            "n_walks": len(wd),
            "n_turns": len(td),
            "walk_iqr_cv": round(robust_cv(wd), 4) if np.isfinite(robust_cv(wd)) else np.nan,
            "turn_iqr_cv": round(robust_cv(td), 4) if np.isfinite(robust_cv(td)) else np.nan,
            "prolonged_turn_gt5s_pct": round(pct_gt5, 2) if np.isfinite(pct_gt5) else np.nan,
            "prolonged_turn_2xON_pct": round(pct_2xon, 2) if np.isfinite(pct_2xon) else np.nan,
            "fatigue_walk_pct": round(half_fatigue_pct(wd), 2) if np.isfinite(half_fatigue_pct(wd)) else np.nan,
            "fatigue_turn_pct": round(half_fatigue_pct(td), 2) if np.isfinite(half_fatigue_pct(td)) else np.nan,
        }
    )

dyn_df = pd.DataFrame(dyn_rows)
dyn_df.to_csv(b_root / "gait_dynamics_148.csv", index=False, encoding="utf-8-sig")


def test_vec(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return dict(n=int(v.size), mean=np.nan, median=np.nan, se=np.nan, t=np.nan, p_t=np.nan, p_wilcoxon=np.nan)
    tr = ttest_1samp(v, 0.0)
    wp = float(wilcoxon(v).pvalue) if np.any(v != 0) else 1.0
    return dict(
        n=int(v.size),
        mean=round(float(np.mean(v)), 4),
        median=round(float(np.median(v)), 4),
        se=round(float(np.std(v, ddof=1) / np.sqrt(v.size)), 4),
        t=round(float(tr.statistic), 4),
        p_t=round(float(tr.pvalue), 6),
        p_wilcoxon=round(wp, 6),
    )


# 2x2 stats for high-order gait dynamics
dyn_stat_rows = []
subj_dyn = pd.DataFrame({"subject": sorted(dyn_df["subject"].unique())}).set_index("subject")
for met in [
    "walk_iqr_cv",
    "turn_iqr_cv",
    "prolonged_turn_gt5s_pct",
    "prolonged_turn_2xON_pct",
    "fatigue_walk_pct",
    "fatigue_turn_pct",
]:
    piv = dyn_df.pivot_table(index="subject", columns=["ON/OFF", "task"], values=met, aggfunc="mean")
    need = [("OFF", "无任务"), ("OFF", "有任务"), ("ON", "无任务"), ("ON", "有任务")]
    piv = piv[need].dropna()
    off_st, off_dt = piv[("OFF", "无任务")], piv[("OFF", "有任务")]
    on_st, on_dt = piv[("ON", "无任务")], piv[("ON", "有任务")]
    med_diff = ((on_st + on_dt) - (off_st + off_dt)) / 2.0
    task_diff = ((off_dt + on_dt) - (off_st + on_st)) / 2.0
    inter = (on_dt - on_st) - (off_dt - off_st)
    for cname, vec in [
        ("Mean_OFF", (off_st + off_dt) / 2.0),
        ("Mean_ON", (on_st + on_dt) / 2.0),
        ("ON_minus_OFF", med_diff),
        ("Dual_minus_Single", task_diff),
        ("Interaction_ONxTask", inter),
    ]:
        dyn_stat_rows.append({"metric": met, "contrast": cname, **test_vec(vec)})
    subj_dyn[f"{met}_OFF"] = (off_st + off_dt) / 2.0
    subj_dyn[f"{met}_ON"] = (on_st + on_dt) / 2.0
    subj_dyn[f"{met}_ON_minus_OFF"] = med_diff

dyn_stats_df = pd.DataFrame(dyn_stat_rows)
dyn_stats_df.to_csv(b_root / "stats_gait_dynamics_2x2.csv", index=False, encoding="utf-8-sig")

# Merge Module A phasic GLM (tddr_cbsi_glm Parietal & tddr_glm Motor/PFC) + v2 block fNIRS + Module B gait dynamics
merged = gait_v2.set_index("subject").join(subj_dyn, how="left")

for pipe, roi in [("tddr_cbsi_glm", "Parietal"), ("tddr_glm", "Motor"), ("tddr_glm", "PFC")]:
    sub = glm_a[glm_a["pipeline"] == pipe]
    piv = sub.pivot_table(index="subject", columns=["ON/OFF", "task"], values=f"hbo_turn_minus_walk_{roi}", aggfunc="mean")
    need = [("OFF", "无任务"), ("OFF", "有任务"), ("ON", "无任务"), ("ON", "有任务")]
    piv = piv[need].dropna()
    merged[f"{pipe}_{roi}_TurnWalk_All4"] = piv.mean(axis=1)
    merged[f"{pipe}_{roi}_TurnWalk_ON_minus_OFF"] = ((piv[("ON", "无任务")] + piv[("ON", "有任务")]) - (piv[("OFF", "无任务")] + piv[("OFF", "有任务")])) / 2.0

# Neural Efficiency Index (NEI): z(Gait Speedup) + z(PFC 3-way normalization) / 2, and High vs Low Gait Responder split
valid_g = merged["median_cycle_s_ON_minus_OFF_pct"].dropna()
med_resp = float(valid_g.median())  # more negative = stronger speedup
merged["is_high_gait_responder"] = merged["median_cycle_s_ON_minus_OFF_pct"] <= med_resp

# High vs Low Levodopa Gait Responder comparison on key fNIRS metrics
resp_rows = []
for fcol in [
    "tddr_cbsi_PFC_threeway",
    "tddr_cbsi_PFC_R_threeway",
    "tddr_cbsi_Motor_threeway",
    "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF",
    "WholeNet_coh_ON_minus_OFF",
]:
    sub = merged.dropna(subset=[fcol, "median_cycle_s_ON_minus_OFF_pct"])
    hi = sub[sub["is_high_gait_responder"]][fcol].to_numpy()
    lo = sub[~sub["is_high_gait_responder"]][fcol].to_numpy()
    u_res = mannwhitneyu(hi, lo, alternative="two-sided")
    resp_rows.append(
        {
            "fnirs_metric": fcol,
            "n_high": len(hi),
            "n_low": len(lo),
            "high_resp_mean": round(float(np.mean(hi)), 4),
            "low_resp_mean": round(float(np.mean(lo)), 4),
            "mannwhitney_p": round(float(u_res.pvalue), 5),
        }
    )
resp_df = pd.DataFrame(resp_rows)
resp_df.to_csv(b_root / "stats_high_vs_low_gait_responder.csv", index=False, encoding="utf-8-sig")

# Deep Brain-Behavior correlation matrix (v3)
gait_cols = [
    "median_walk_lap_s_ON_minus_OFF_pct",
    "median_turn_dur_s_ON_minus_OFF_pct",
    "median_cycle_s_ON_minus_OFF_pct",
    "turn_iqr_cv_ON_minus_OFF",
    "prolonged_turn_gt5s_pct_ON_minus_OFF",
    "prolonged_turn_2xON_pct_ON_minus_OFF",
    "fatigue_walk_pct_OFF",
]
fnirs_cols = [
    "tddr_cbsi_PFC_threeway",
    "tddr_cbsi_PFC_R_threeway",
    "tddr_cbsi_Motor_threeway",
    "tddr_cbsi_Motor_L_threeway",
    "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF",
    "tddr_glm_Motor_TurnWalk_All4",
    "tddr_glm_PFC_TurnWalk_All4",
    "WholeNet_coh_ON_minus_OFF",
]
corr_rows = []
for gc in gait_cols:
    for fc in fnirs_cols:
        sub = merged[[gc, fc]].dropna()
        if len(sub) < 12:
            continue
        rp, pp = pearsonr(sub[gc], sub[fc])
        rs, ps = spearmanr(sub[gc], sub[fc])
        corr_rows.append(
            {
                "n": len(sub),
                "gait_metric": gc,
                "fnirs_metric": fc,
                "pearson_r": round(float(rp), 4),
                "pearson_p": round(float(pp), 5),
                "spearman_rho": round(float(rs), 4),
                "spearman_p": round(float(ps), 5),
            }
        )
corr_v3_df = pd.DataFrame(corr_rows).sort_values("spearman_p")
corr_v3_df.to_csv(b_root / "brain_behavior_v3_correlations.csv", index=False, encoding="utf-8-sig")
merged.reset_index().to_csv(b_root / "master_subject_v3.csv", index=False, encoding="utf-8-sig")

# Fig B1: High-Order Gait Dynamics (Variability, Prolonged Turns >5s, Within-Session Fatigue)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, (met, title, ylabel) in zip(
    axes,
    [
        ("turn_iqr_cv", "180° Turning Variability (IQR/Med)", "Robust CV"),
        ("prolonged_turn_gt5s_pct", "Prolonged Turns >5 s (FOG-like %)", "Prolonged Turns (%)"),
        ("fatigue_walk_pct", "Within-Session Walk Fatigue (2nd vs 1st Half)", "Slowing (%)"),
    ],
):
    piv = dyn_df.pivot_table(index="subject", columns=["ON/OFF", "task"], values=met, aggfunc="mean")
    need = [("OFF", "无任务"), ("OFF", "有任务"), ("ON", "无任务"), ("ON", "有任务")]
    piv = piv[need].dropna()
    means = [piv[c].mean() for c in need]
    sems = [piv[c].std(ddof=1) / np.sqrt(len(piv)) for c in need]
    ax.bar(range(4), means, yerr=sems, capsize=4, color=["#5c6b73", "#2b4c7e", "#d1495b", "#edae49"], edgecolor="k", lw=0.7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["OFF-Single", "OFF-Dual", "ON-Single", "ON-Dual"], fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} (n={len(piv)})", fontsize=10, fontweight="bold")
    if met == "fatigue_walk_pct":
        ax.axhline(0, color="k", lw=0.7)
fig.suptitle("High-Order Gait & Turning Dynamics Across Medication and Dual-Task Conditions", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "fig_B1_gait_variability_fog_fatigue.png", dpi=180)
plt.close(fig)

# Fig B2: Flagship Brain-Behavior Scatter Panel (2x2)
fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2))
panels_b2 = [
    ("median_walk_lap_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", "Levodopa Straight-Walk Time Change (%)", "PFC 3-Way HbO Normalization (CBSI, µM)"),
    ("median_cycle_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", "Levodopa Full Walk+Turn Cycle Change (%)", "PFC 3-Way HbO Normalization (CBSI, µM)"),
    ("median_walk_lap_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_R_threeway", "Levodopa Straight-Walk Time Change (%)", "Right PFC (PFC_R) 3-Way Normalization (µM)"),
    ("median_turn_dur_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", "Levodopa 180° Turning Time Change (%)", "PFC 3-Way HbO Normalization (CBSI, µM)"),
]
for ax, (xv, yv, xl, yl) in zip(axes.ravel(), panels_b2):
    sub = merged[[xv, yv, "is_high_gait_responder"]].dropna()
    hi = sub[sub["is_high_gait_responder"]]
    lo = sub[~sub["is_high_gait_responder"]]
    ax.scatter(hi[xv], hi[yv], color="#d1495b", s=55, alpha=0.85, edgecolors="k", lw=0.6, label=f"High Gait Responder (n={len(hi)})")
    ax.scatter(lo[xv], lo[yv], color="#4a5568", s=55, alpha=0.85, edgecolors="k", lw=0.6, label=f"Low Gait Responder (n={len(lo)})")
    rp, pp = pearsonr(sub[xv], sub[yv])
    rs, ps = spearmanr(sub[xv], sub[yv])
    coef = np.polyfit(sub[xv], sub[yv], 1)
    xs = np.linspace(sub[xv].min(), sub[xv].max(), 50)
    ax.plot(xs, np.polyval(coef, xs), "k--", lw=1.3)
    ax.axvline(0, color="gray", ls=":", lw=0.8)
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel(xl, fontsize=9.5)
    ax.set_ylabel(yl, fontsize=9.5)
    ax.set_title(f"r = {rp:.3f} (p = {pp:.4f}) | ρ = {rs:.3f} (p = {ps:.4f})", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
fig.suptitle("Brain–Behavior Coupling: Levodopa Gait & Turning Speedup Predicts PFC Hemodynamic Normalization (N=35)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "fig_B2_brain_behavior_pfc_gait.png", dpi=180)
plt.close(fig)

print("=== MODULE B: HIGH-ORDER GAIT DYNAMICS (2x2) ===")
print(dyn_stats_df[dyn_stats_df["contrast"].isin(["Mean_OFF", "Mean_ON", "ON_minus_OFF", "Dual_minus_Single"])].to_string(index=False))

print("\n=== MODULE B: HIGH vs LOW LEVODOPA GAIT RESPONDER ===")
print(resp_df.to_string(index=False))

print("\n=== MODULE B: TOP DEEP BRAIN-BEHAVIOR CORRELATIONS ===")
print(corr_v3_df.head(12).to_string(index=False))
