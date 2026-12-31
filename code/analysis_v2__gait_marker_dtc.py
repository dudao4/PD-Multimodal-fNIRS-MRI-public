from study_paths import configured_path
# -*- coding: utf-8 -*-
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import ttest_1samp, wilcoxon, pearsonr, spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

base_root = Path(configured_path('PD_WORK_ROOT', 'analysis'))
v2_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v2'))
g_root = v2_root / "gait_behavior"
g_root.mkdir(parents=True, exist_ok=True)
fig_dir = v2_root / "figures"

ev = pd.read_csv(base_root / "events_conditions.csv")
act = pd.read_csv(v2_root / "activation_v2.csv")
net = pd.read_csv(v2_root / "connectivity_clinical" / "connectivity_networks.csv")

walk_ev = ev[ev["posture"] == "行走"].copy().reset_index(drop=True)
assert len(walk_ev) == 148


def parse_walk_turn_segments(t, st):
    """
    Parse Huichuang '11=walk, 22=turn' marker stream.
    In the merged event sequence, consecutive ('1','1') pairs denote a straight walking lap
    and consecutive ('2','2') pairs denote a 180-degree turn.
    """
    st = np.asarray(st)
    if st.ndim != 2 or st.shape[0] != len(t) or st.shape[1] < 2:
        return [], [], 0, 0
    t1 = t[np.where(st[:, 0] != 0)[0]]
    t2 = t[np.where(st[:, 1] != 0)[0]]
    evts = sorted([(float(x), "1") for x in t1] + [(float(x), "2") for x in t2], key=lambda z: z[0])

    walk_durs = []
    turn_durs = []
    i = 0
    while i < len(evts) - 1:
        t_a, c_a = evts[i]
        t_b, c_b = evts[i + 1]
        dt = t_b - t_a
        if c_a == "1" and c_b == "1" and dt >= 1.5:
            walk_durs.append(dt)
            i += 2
        elif c_a == "2" and c_b == "2" and dt >= 0.4:
            turn_durs.append(dt)
            i += 2
        else:
            # Skip unmatched transition/stray press
            i += 1
    return walk_durs, turn_durs, len(t1), len(t2)


rows = []
for _, r in walk_ev.iterrows():
    m = loadmat(r["full_path"], squeeze_me=True, struct_as_record=False, variable_names=["time", "stimulus"])
    t = np.asarray(m["time"], float).ravel()
    t = t - t[0]
    wd, td, n1, n2 = parse_walk_turn_segments(t, m["stimulus"])
    dur_s = float(t[-1])
    med_w = float(np.median(wd)) if len(wd) >= 1 else np.nan
    med_t = float(np.median(td)) if len(td) >= 1 else np.nan
    mean_w = float(np.mean(wd)) if len(wd) >= 1 else np.nan
    mean_t = float(np.mean(td)) if len(td) >= 1 else np.nan
    cycle_s = (med_w + med_t) if (np.isfinite(med_w) and np.isfinite(med_t)) else np.nan
    # Active span lap rate (laps per minute between first and last marker)
    laps_per_min = (len(wd) / (dur_s / 60.0)) if (len(wd) >= 1 and dur_s > 0) else np.nan
    rows.append(
        {
            "subject": r["subject"],
            "ON/OFF": r["ON/OFF"],
            "task": r["task"],
            "condition": r["condition"],
            "duration_s": round(dur_s, 1),
            "n_marker_1": n1,
            "n_marker_2": n2,
            "n_walk_laps": len(wd),
            "n_turns": len(td),
            "median_walk_lap_s": round(med_w, 3) if np.isfinite(med_w) else np.nan,
            "mean_walk_lap_s": round(mean_w, 3) if np.isfinite(mean_w) else np.nan,
            "median_turn_dur_s": round(med_t, 3) if np.isfinite(med_t) else np.nan,
            "mean_turn_dur_s": round(mean_t, 3) if np.isfinite(mean_t) else np.nan,
            "median_cycle_s": round(cycle_s, 3) if np.isfinite(cycle_s) else np.nan,
            "laps_per_min": round(laps_per_min, 3) if np.isfinite(laps_per_min) else np.nan,
        }
    )

gait_df = pd.DataFrame(rows)
gait_df.to_csv(g_root / "gait_metrics_148.csv", index=False, encoding="utf-8-sig")

# Compute subject-level 2x2 behavioral table (require valid walk & turn in all 4 walking conditions)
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


stat_rows = []
subj_gait = pd.DataFrame({"subject": sorted(gait_df["subject"].unique())}).set_index("subject")

for metric in ["median_walk_lap_s", "median_turn_dur_s", "median_cycle_s", "laps_per_min"]:
    piv = gait_df.pivot_table(index="subject", columns=["ON/OFF", "task"], values=metric, aggfunc="mean")
    need = [("OFF", "无任务"), ("OFF", "有任务"), ("ON", "无任务"), ("ON", "有任务")]
    piv = piv[need].dropna()

    off_st = piv[("OFF", "无任务")]
    off_dt = piv[("OFF", "有任务")]
    on_st = piv[("ON", "无任务")]
    on_dt = piv[("ON", "有任务")]

    # Raw & percentage Dual-Task Cost (positive = slower for duration metrics)
    dt_off = off_dt - off_st
    dt_on = on_dt - on_st
    dtc_off_pct = (dt_off / off_st) * 100.0
    dtc_on_pct = (dt_on / on_st) * 100.0
    med_main = ((on_st + on_dt) / 2.0) - ((off_st + off_dt) / 2.0)
    med_pct = (med_main / ((off_st + off_dt) / 2.0)) * 100.0
    task_main = ((off_dt + on_dt) / 2.0) - ((off_st + on_st) / 2.0)
    inter = dt_on - dt_off
    inter_pct = dtc_on_pct - dtc_off_pct

    for cname, vec in [
        ("ON_minus_OFF_main", med_main),
        ("ON_minus_OFF_pct", med_pct),
        ("Dual_minus_Single_main", task_main),
        ("Dual_minus_Single_OFF", dt_off),
        ("Dual_minus_Single_ON", dt_on),
        ("DTC_pct_OFF", dtc_off_pct),
        ("DTC_pct_ON", dtc_on_pct),
        ("Interaction_ONxTask", inter),
        ("Interaction_DTC_pct", inter_pct),
    ]:
        stat_rows.append({"metric": metric, "contrast": cname, **test_vec(vec)})

    subj_gait[f"{metric}_OFF_ST"] = off_st
    subj_gait[f"{metric}_OFF_DT"] = off_dt
    subj_gait[f"{metric}_ON_ST"] = on_st
    subj_gait[f"{metric}_ON_DT"] = on_dt
    subj_gait[f"{metric}_DTC_OFF_pct"] = dtc_off_pct
    subj_gait[f"{metric}_DTC_ON_pct"] = dtc_on_pct
    subj_gait[f"{metric}_ON_minus_OFF_pct"] = med_pct
    subj_gait[f"{metric}_DTC_ON_minus_OFF_pct"] = inter_pct

gait_stats_df = pd.DataFrame(stat_rows)
gait_stats_df.to_csv(g_root / "gait_stats_2x2.csv", index=False, encoding="utf-8-sig")

# Merge with fNIRS activation & connectivity for Brain-Behavior correlations
def get_fnirs_contrasts(df_sub, col):
    piv = df_sub.pivot_table(index="subject", columns=["ON/OFF", "posture", "task"], values=col, aggfunc="mean")
    w_off = piv[("OFF", "行走", "有任务")] - piv[("OFF", "行走", "无任务")]
    w_on = piv[("ON", "行走", "有任务")] - piv[("ON", "行走", "无任务")]
    s_off = piv[("OFF", "坐位", "有任务")] - piv[("OFF", "坐位", "无任务")]
    s_on = piv[("ON", "坐位", "有任务")] - piv[("ON", "坐位", "无任务")]
    return pd.DataFrame(
        {
            "threeway": (s_on - w_on) - (s_off - w_off),
            "walk_dual_OFF": w_off,
            "walk_dual_ON": w_on,
            "ON_minus_OFF_walk_dual": w_on - w_off,
        }
    )


bb_df = subj_gait.copy()
for pipe in ["baseline_tddr", "tddr_cbsi"]:
    sub_a = act[(act["pipeline"] == pipe) & (act["window"] == "fixed_10_100s")]
    for roi in ["Global", "PFC", "Motor", "Parietal", "PFC_R", "Motor_L", "Motor_R"]:
        c = get_fnirs_contrasts(sub_a, f"hbo_{roi}")
        for k in c.columns:
            bb_df[f"{pipe}_{roi}_{k}"] = c[k]

# Also add WholeNet_Mean_coh ON-OFF
piv_coh = net.pivot_table(index="subject", columns=["ON/OFF", "posture", "task"], values="WholeNet_Mean_coh", aggfunc="mean")
bb_df["WholeNet_coh_ON_minus_OFF"] = (
    (piv_coh[("ON", "行走", "无任务")] + piv_coh[("ON", "行走", "有任务")] + piv_coh[("ON", "坐位", "无任务")] + piv_coh[("ON", "坐位", "有任务")])
    - (piv_coh[("OFF", "行走", "无任务")] + piv_coh[("OFF", "行走", "有任务")] + piv_coh[("OFF", "坐位", "无任务")] + piv_coh[("OFF", "坐位", "有任务")])
) / 4.0

bb_df.reset_index().to_csv(g_root / "subject_gait_fnirs_merged.csv", index=False, encoding="utf-8-sig")

# Brain-behavior correlations
gait_vars = [
    "median_walk_lap_s_DTC_OFF_pct",
    "median_turn_dur_s_DTC_OFF_pct",
    "median_cycle_s_DTC_OFF_pct",
    "median_walk_lap_s_ON_minus_OFF_pct",
    "median_turn_dur_s_ON_minus_OFF_pct",
    "median_cycle_s_ON_minus_OFF_pct",
    "median_cycle_s_DTC_ON_minus_OFF_pct",
]
fnirs_vars = [
    "baseline_tddr_Motor_threeway",
    "baseline_tddr_PFC_threeway",
    "baseline_tddr_Motor_walk_dual_OFF",
    "baseline_tddr_Motor_ON_minus_OFF_walk_dual",
    "tddr_cbsi_Motor_threeway",
    "tddr_cbsi_PFC_threeway",
    "tddr_cbsi_Motor_L_threeway",
    "tddr_cbsi_PFC_R_threeway",
    "tddr_cbsi_Motor_walk_dual_OFF",
    "tddr_cbsi_Motor_ON_minus_OFF_walk_dual",
    "WholeNet_coh_ON_minus_OFF",
]

bb_rows = []
for gv in gait_vars:
    for fv in fnirs_vars:
        x = bb_df[gv].to_numpy()
        y = bb_df[fv].to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 10:
            continue
        rp, pp = pearsonr(x[ok], y[ok])
        rs, ps = spearmanr(x[ok], y[ok])
        bb_rows.append(
            {
                "n": int(ok.sum()),
                "gait_var": gv,
                "fnirs_var": fv,
                "pearson_r": round(float(rp), 4),
                "pearson_p": round(float(pp), 5),
                "spearman_rho": round(float(rs), 4),
                "spearman_p": round(float(ps), 5),
            }
        )
bb_stats_df = pd.DataFrame(bb_rows).sort_values("spearman_p")
bb_stats_df.to_csv(g_root / "brain_behavior_correlations.csv", index=False, encoding="utf-8-sig")

# Fig 6: Behavioral 2x2 bar plots (Walk lap time, Turn duration, Cycle time) + Top Brain-Behavior scatter
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, (met, title, ylabel) in zip(
    axes,
    [
        ("median_walk_lap_s", "Straight Walking Lap Time", "Median Lap Duration (s)"),
        ("median_turn_dur_s", "180° Turning Duration", "Median Turn Duration (s)"),
        ("laps_per_min", "Walking Cadence (Laps/min)", "Laps per Minute"),
    ],
):
    piv = gait_df.pivot_table(index="subject", columns=["ON/OFF", "task"], values=met, aggfunc="mean")
    need = [("OFF", "无任务"), ("OFF", "有任务"), ("ON", "无任务"), ("ON", "有任务")]
    piv = piv[need].dropna()
    means = [piv[c].mean() for c in need]
    sems = [piv[c].std(ddof=1) / np.sqrt(len(piv)) for c in need]
    ax.bar(range(4), means, yerr=sems, capsize=4, color=["#5c6b73", "#2b4c7e", "#d1495b", "#edae49"], edgecolor="black", lw=0.7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["OFF-Single", "OFF-Dual", "ON-Single", "ON-Dual"], fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} (n={len(piv)})", fontsize=10.5, fontweight="bold")
fig.suptitle("Proxy Gait & Turning Behavior Extracted from 11=Walk / 22=Turn Markers", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "fig6_gait_behavior_2x2.png", dpi=180)
plt.close(fig)

print("=== GAIT MARKER COVERAGE ===")
print("Valid walk_lap rows:", gait_df["median_walk_lap_s"].notna().sum(), "/ 148")
print("Valid turn_dur rows:", gait_df["median_turn_dur_s"].notna().sum(), "/ 148")
print("Complete 4-cond subjects (walk & turn):", subj_gait["median_cycle_s_OFF_ST"].notna().sum(), "/ 37")

print("\n=== 2x2 BEHAVIORAL GAIT STATS ===")
print(gait_stats_df[gait_stats_df["contrast"].isin(["ON_minus_OFF_main", "ON_minus_OFF_pct", "Dual_minus_Single_main", "DTC_pct_OFF", "DTC_pct_ON", "Interaction_DTC_pct"])].to_string(index=False))

print("\n=== TOP BRAIN-BEHAVIOR CORRELATIONS (sorted by spearman_p) ===")
print(bb_stats_df.head(12).to_string(index=False))
