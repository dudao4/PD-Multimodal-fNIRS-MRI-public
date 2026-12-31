"""
Phase IV-Cortical Step 1:
Exact Brodmann Area Anatomical ROI Mapping & Within-Subject Statistical Re-Analysis (N=37)
Uses official Talairach/Brodmann probabilistic table (布罗德曼分区(1).csv).
"""
from study_paths import configured_path
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon
from statsmodels.stats.multitest import multipletests

OUT_DIR = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri/phase4_cortical_source'))
OUT_DIR.mkdir(parents=True, exist_ok=True)
BA_CSV = Path(__file__).resolve().parent.parent / "tables" / "source_optode_brodmann_47ch.csv"

# 1. Parse 布罗德曼分区(1).csv for CH1..CH47
lines = BA_CSV.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
ch_ba = {}
cur_ch = None
for line in lines:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        continue
    m = re.match(r"CH(\d+)\s*\(([^)]+)\)", parts[0])
    if m:
        cur_ch = int(m.group(1))
        ch_ba[cur_ch] = {"sd_mni": m.group(2), "bas": []}
    if cur_ch is not None and parts[1] and parts[2]:
        try:
            pct = float(parts[2])
            ba_num = int(re.match(r"(\d+)", parts[1]).group(1))
            ch_ba[cur_ch]["bas"].append((ba_num, parts[1], pct))
        except Exception:
            pass
    elif parts[0] != "" and not m:
        cur_ch = None

# Assign each channel to its primary dominant Brodmann functional cluster
def ba_to_cluster(ba_num):
    if ba_num in [10, 11]:
        return "Frontopolar_OFC_BA10_11"
    if ba_num in [45, 46, 47, 9]:
        return "DLPFC_IFG_BA45_46_47"
    if ba_num in [6, 8]:
        return "Premotor_SMA_BA6_8"
    if ba_num in [1, 2, 3, 4]:
        return "Primary_SM1_BA1_4"
    if ba_num == 40:
        return "Supramarginal_IPL_BA40"
    if ba_num in [5, 7, 19]:
        return "Superior_Parietal_POJ_BA7"
    return f"Other_BA{ba_num}"

rows = []
for ch in sorted(ch_ba.keys()):
    bas = sorted(ch_ba[ch]["bas"], key=lambda x: x[2], reverse=True)
    dom_num, dom_lbl, dom_pct = bas[0]
    # Also compute weighted cluster probabilities
    c_weights = {}
    for bn, _, pct in bas:
        cl = ba_to_cluster(bn)
        c_weights[cl] = c_weights.get(cl, 0.0) + pct
    dom_cluster = max(c_weights.items(), key=lambda x: x[1])[0]
    rows.append({
        "channel": ch,
        "sd_mni": ch_ba[ch]["sd_mni"],
        "dominant_ba": dom_num,
        "dominant_ba_label": dom_lbl,
        "dominant_ba_pct": round(dom_pct, 4),
        "brodmann_roi": dom_cluster,
        "brodmann_roi_pct": round(c_weights[dom_cluster], 4),
    })
ba_df = pd.DataFrame(rows)
ba_df.to_csv(OUT_DIR / "channel_brodmann_mapping_47ch.csv", index=False, encoding="utf-8-sig")
print("=== 47-CHANNEL BRODMANN ROI COUNTS ===")
print(ba_df["brodmann_roi"].value_counts().to_string())

# 2. Compute exact within-subject 3-way interaction & sitting ON task activation & 180-deg turning GLM per Brodmann ROI
ch_act = pd.read_csv(configured_path('PD_WORK_ROOT', 'analysis_v2/channel_activation_v2.csv'))
# Check columns of channel_activation_v2.csv
print("\nchannel_activation_v2 cols:", list(ch_act.columns)[:12])
ch_act = ch_act.merge(ba_df[["channel", "brodmann_roi"]], on="channel", how="left")

# Aggregate per subject x condition x brodmann_roi (good channels only, tddr_cbsi, hbo_uM)
sub_c = ch_act[(ch_act["pipeline"] == "tddr_cbsi") & (ch_act["good_channel"] == True)].copy()
val_col = "hbo_uM"
grp = sub_c.groupby(["subject", "ON/OFF", "posture", "task", "brodmann_roi"])[val_col].mean().unstack(["ON/OFF", "posture", "task"])

stat_rows = []
for roi in sorted(ba_df["brodmann_roi"].unique()):
    g = grp.xs(roi, level="brodmann_roi")
    # 3-way: (ON_sit_task - ON_sit_no) - (ON_walk_task - ON_walk_no) - [(OFF_sit_task - OFF_sit_no) - (OFF_walk_task - OFF_walk_no)]
    walk_off = g[("OFF", "行走", "有任务")] - g[("OFF", "行走", "无任务")]
    walk_on = g[("ON", "行走", "有任务")] - g[("ON", "行走", "无任务")]
    sit_off = g[("OFF", "坐位", "有任务")] - g[("OFF", "坐位", "无任务")]
    sit_on = g[("ON", "坐位", "有任务")] - g[("ON", "坐位", "无任务")]
    three_way = (sit_on - walk_on) - (sit_off - walk_off)

    for cname, ser in [("three_way_ON_posture_task", three_way), ("walk_dual_OFF", walk_off),
                       ("walk_dual_ON", walk_on), ("sit_task_ON", sit_on), ("sit_task_ON_minus_OFF", sit_on - sit_off)]:
        v = ser.dropna().values
        t_val, p_val = ttest_1samp(v, 0.0)
        _, pw = wilcoxon(v)
        stat_rows.append({
            "brodmann_roi": roi, "n_ch": int((ba_df["brodmann_roi"] == roi).sum()),
            "contrast": cname, "n": len(v), "mean": round(v.mean(), 5), "se": round(v.std(ddof=1)/np.sqrt(len(v)), 5),
            "t": round(t_val, 4), "p_t": round(p_val, 5), "p_wilcoxon": round(pw, 5)
        })

sdf = pd.DataFrame(stat_rows)
for cname in sdf["contrast"].unique():
    m = sdf["contrast"] == cname
    sdf.loc[m, "q_bh_6ba"] = np.round(multipletests(sdf.loc[m, "p_t"], method="fdr_bh")[1], 5)

sdf.to_csv(OUT_DIR / "step1_brodmann_6roi_stats_tddr_cbsi.csv", index=False, encoding="utf-8-sig")
print("\n=== STEP 1: BRODMANN 6-ROI STATS (tddr_cbsi, N=37) ===")
for cname in ["three_way_ON_posture_task", "sit_task_ON"]:
    print(f"\n--- {cname} ---")
    print(sdf[sdf["contrast"] == cname][["brodmann_roi", "n_ch", "mean", "t", "p_t", "p_wilcoxon", "q_bh_6ba"]].sort_values("p_t").to_string(index=False))
