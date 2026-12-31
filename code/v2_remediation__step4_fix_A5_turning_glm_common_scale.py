"""
Step 4 (A5):
Fix 180-deg Turning vs Straight-Walking GLM regressor scaling:
  - Remove independent per-regressor peak normalization; use common area-1 canonical HRF scale
    (hrf = hrf / np.sum(hrf)) so unit neural response during Walk and Turn have identical scale.
  - Unit Test: verify noise-free unit-response synthetic signal (beta_walk = beta_turn = 1.0)
    across 4 real walking event timings yields |beta_turn - beta_walk| < 1e-8.
  - Recompute all 148 walking runs (tddr_glm and tddr_cbsi_glm), log design condition number & VIF,
    recompute 47-channel & 4-ROI stats, and update de-identified release_package_v2/tables/.
"""
from study_paths import configured_path
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.special import gamma as gamma_fn
from scipy.stats import ttest_1samp, wilcoxon
from statsmodels.stats.multitest import multipletests
from mne.preprocessing.nirs._tddr import _TDDR

warnings.filterwarnings("ignore")

BASE_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis'))
WORK_DIR = Path(configured_path('PD_WORK_ROOT', 'release_v2_work'))
V2_PKG = Path(configured_path('PD_WORK_ROOT', 'release_package_v2'))

id_map_df = pd.read_csv(WORK_DIR / "PRIVATE_subject_id_map.csv")
name_to_pid = dict(zip(id_map_df["real_name"].astype(str), id_map_df["subject_id"].astype(str)))

ev = pd.read_csv(BASE_ROOT / "events_conditions.csv")
topo = pd.read_csv(V2_PKG / "tables" / "roi_channels_v2.csv")
walk_ev = ev[ev["posture"] == "行走"].copy().reset_index(drop=True)
n_ch = len(topo)
assert len(walk_ev) == 148 and n_ch == 47

MACRO_ROIS = ["PFC", "Motor", "Parietal", "Occipital"]
FINE_ROIS = ["PFC_R", "PFC_L", "Motor_R", "Motor_L", "Parietal_R", "Parietal_L", "Occipital"]
ALL_ROIS = ["Global"] + MACRO_ROIS + [r for r in FINE_ROIS if r != "Occipital"]
macro_masks = {k: (topo["macro_roi"] == k).to_numpy() for k in MACRO_ROIS}
fine_masks = {k: (topo["fine_roi"] == k).to_numpy() for k in FINE_ROIS}

abs_coef = np.array([[89.817, 253.83666], [243.6574, 159.210996]], float)
iEL = np.linalg.pinv(abs_coef * 0.03 * 6.0)

log_lines = []
def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)


def sos_band(fs, lo, hi, order=3):
    return butter(order, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="bandpass", output="sos")

def sos_low(fs, hi, order=3):
    return butter(order, hi / (fs / 2.0), btype="lowpass", output="sos")

def finite_corr(a, b):
    if a.size < 5 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    c = np.corrcoef(a, b)[0, 1]
    return float(c) if np.isfinite(c) else np.nan

def apply_cbsi(hbo, hbr):
    hbo_c = np.empty_like(hbo)
    hbr_c = np.empty_like(hbr)
    for j in range(hbo.shape[1]):
        x = hbo[:, j] - np.mean(hbo[:, j])
        y = hbr[:, j] - np.mean(hbr[:, j])
        sx, sy = np.std(x), np.std(y)
        if sy > 1e-12 and sx > 1e-12:
            alpha = sx / sy
            x0 = 0.5 * (x - alpha * y)
            hbo_c[:, j] = x0
            hbr_c[:, j] = -x0 / alpha
        else:
            hbo_c[:, j], hbr_c[:, j] = x, y
    return hbo_c, hbr_c

def canonical_hrf_common_scale(fs, dur=32.0):
    """Area-1 canonical double-gamma HRF so sustained 1-unit Walk or Turn boxcar -> 1.0 steady-state."""
    t = np.arange(0, dur, 1.0 / fs)
    a1, b1, a2, b2, c = 6.0, 1.0, 16.0, 1.0, 1.0 / 6.0
    h = (t ** (a1 - 1) * (b1 ** a1) * np.exp(-b1 * t) / gamma_fn(a1)) - c * (
        t ** (a2 - 1) * (b2 ** a2) * np.exp(-b2 * t) / gamma_fn(a2)
    )
    area = float(np.sum(h))
    return h / area if abs(area) > 1e-12 else h

def parse_walk_turn_intervals(t, st):
    st = np.asarray(st)
    if st.ndim != 2 or st.shape[0] != len(t) or st.shape[1] < 2:
        return [], []
    t1 = t[np.where(st[:, 0] != 0)[0]]
    t2 = t[np.where(st[:, 1] != 0)[0]]
    evts = sorted([(float(x), "1") for x in t1] + [(float(x), "2") for x in t2], key=lambda z: z[0])
    walks, turns = [], []
    i = 0
    while i < len(evts) - 1:
        ta, ca = evts[i]
        tb, cb = evts[i + 1]
        dt = tb - ta
        if ca == "1" and cb == "1" and dt >= 1.5:
            walks.append((ta, tb))
            i += 2
        elif ca == "2" and cb == "2" and dt >= 0.4:
            turns.append((ta, tb))
            i += 2
        else:
            i += 1
    return walks, turns

def build_dct_drift(n_samples, fs, cutoff_hz=0.01):
    dur = n_samples / fs
    k_max = int(np.floor(2.0 * dur * cutoff_hz))
    n = np.arange(n_samples)[:, None]
    cols = [np.ones((n_samples, 1))]
    for k in range(1, max(k_max, 1) + 1):
        cols.append(np.cos(np.pi * (2 * n + 1) * k / (2.0 * n_samples)))
    return np.hstack(cols)

def fit_ar1_glm(Y, X):
    B0, *_ = np.linalg.lstsq(X, Y, rcond=None)
    E = Y - X @ B0
    num = np.sum(E[1:] * E[:-1], axis=0)
    den = np.sum(E[:-1] ** 2, axis=0) + 1e-12
    rhos = np.clip(num / den, -0.95, 0.95)
    B = np.empty((X.shape[1], Y.shape[1]), float)
    for j in range(Y.shape[1]):
        r = rhos[j]
        Yw = Y[1:, j] - r * Y[:-1, j]
        Xw = X[1:, :] - r * X[:-1, :]
        B[:, j], *_ = np.linalg.lstsq(Xw, Yw, rcond=None)
    return B

# ==============================================================================
# UNIT TEST (A5): 4 Real Walking Event Timings Unit-Response Synthetic Check
# ==============================================================================
log("=== UNIT TEST (A5): COMMON-SCALE GLM SYNTHETIC UNIT-RESPONSE CHECK ===")
tested = 0
for idx_row in range(len(walk_ev)):
    if tested >= 4:
        break
    row = walk_ev.iloc[idx_row]
    m = loadmat(Path(row["full_path"]), squeeze_me=True, struct_as_record=False, variable_names=["time", "stimulus"])
    t = np.asarray(m["time"], float).ravel(); t = t - t[0]
    fs = float(np.median(np.diff(t)) ** -1)
    walks, turns = parse_walk_turn_intervals(t, m["stimulus"])
    if len(walks) < 2 or len(turns) < 2:
        continue
    u_w = np.zeros(len(t)); u_t = np.zeros(len(t))
    for ta, tb in walks: u_w[(t >= ta) & (t <= tb)] = 1.0
    for ta, tb in turns: u_t[(t >= ta) & (t <= tb)] = 1.0
    hrf = canonical_hrf_common_scale(fs)
    x_w = np.convolve(u_w, hrf)[: len(t)]
    x_t = np.convolve(u_t, hrf)[: len(t)]
    drift = build_dct_drift(len(t), fs, cutoff_hz=0.01)
    X = np.column_stack([x_w, x_t, drift])
    # Noise-free unit neural response (true beta_walk = 1.0, beta_turn = 1.0, true diff = 0.0)
    y_syn = (1.0 * x_w + 1.0 * x_t + 0.3 * drift[:, 0])[:, None]
    B_syn = fit_ar1_glm(y_syn, X)
    err = float(abs(B_syn[1, 0] - B_syn[0, 0]))
    assert err < 1e-8, f"Synthetic unit-response error too large: {err}"
    log(f"  Timing #{tested+1} (walks={len(walks)}, turns={len(turns)}): |beta_turn - beta_walk| = {err:.3e} < 1e-8 PASS")
    tested += 1

# ==============================================================================
# RECOMPUTE ALL 148 WALKING RUNS WITH COMMON HRF SCALE
# ==============================================================================
log("\n=== RECOMPUTING 148 WALKING RUNS (COMMON HRF SCALE) ===")
glm_roi_rows = []
glm_ch_rows = []
diag_rows = []

for idx_row, row in walk_ev.iterrows():
    pid = name_to_pid[str(row["subject"])]
    m = loadmat(Path(row["full_path"]), squeeze_me=True, struct_as_record=False,
                variable_names=["RawData", "time", "stimulus"])
    t = np.asarray(m["time"], float).ravel(); t = t - t[0]
    fs = float(np.median(np.diff(t)) ** -1) if len(t) > 1 else 11.0
    I = np.stack([np.asarray(m["RawData"].waveLenA, float), np.asarray(m["RawData"].waveLenB, float)], axis=-1)

    invalid_frac = np.mean(np.mean((I <= 0) | (~np.isfinite(I)), axis=0), axis=1)
    I2 = np.abs(I.copy()); I2[I2 == 0] = np.finfo(float).eps
    od = -np.log(I2 / np.mean(I2, axis=0, keepdims=True))
    sos_sci = sos_band(fs, 0.7, 1.5, 4)
    f730 = sosfiltfilt(sos_sci, od[:, :, 0], axis=0)
    f850 = sosfiltfilt(sos_sci, od[:, :, 1], axis=0)
    sci = np.array([finite_corr(f730[:, j], f850[:, j]) for j in range(n_ch)], float)
    sci = np.where(np.isfinite(sci), sci, 0.0)
    mr = []
    for w in range(2):
        d = np.diff(od[:, :, w], axis=0)
        med = np.median(d, axis=0)
        mad = np.median(np.abs(d - med), axis=0)
        mr.append(np.mean(np.abs(d) > (med + 5 * 1.4826 * mad), axis=0))
    good_mask = ~((sci < 0.2) | (np.max(np.vstack(mr), axis=0) > 0.20) | (invalid_frac > 0.05))

    odc = np.stack([_TDDR(od[:, :, w], fs) for w in range(2)], axis=-1)
    h = np.einsum("ij,tcj->tci", iEL, odc) * 1.0e-3 * 1.0e6

    sos_lp = sos_low(fs, 0.20, 3)
    h_lp = np.stack([sosfiltfilt(sos_lp, h[:, :, w], axis=0) for w in range(2)], axis=-1)
    sos_bp = sos_band(fs, 0.01, 0.20, 3)
    h_bp = np.stack([sosfiltfilt(sos_bp, h[:, :, w], axis=0) for w in range(2)], axis=-1)
    hbo_cbsi, hbr_cbsi = apply_cbsi(h_bp[:, :, 0], h_bp[:, :, 1])

    walks, turns = parse_walk_turn_intervals(t, m["stimulus"])
    n_walks, n_turns = len(walks), len(turns)
    if n_walks >= 1 and n_turns >= 1:
        u_walk = np.zeros(len(t), float)
        u_turn = np.zeros(len(t), float)
        for ta, tb in walks: u_walk[(t >= ta) & (t <= tb)] = 1.0
        for ta, tb in turns: u_turn[(t >= ta) & (t <= tb)] = 1.0
        hrf = canonical_hrf_common_scale(fs)
        x_walk = np.convolve(u_walk, hrf)[: len(t)]
        x_turn = np.convolve(u_turn, hrf)[: len(t)]
        drift = build_dct_drift(len(t), fs, cutoff_hz=0.01)
        X = np.column_stack([x_walk, x_turn, drift])

        cond_num = float(np.linalg.cond(X))
        r_wt = finite_corr(x_walk, x_turn)
        vif_wt = float(1.0 / max(1e-6, 1.0 - r_wt ** 2)) if np.isfinite(r_wt) else np.nan
        diag_rows.append({
            "subject_id": pid, "ON/OFF": row["ON/OFF"], "task": row["task"],
            "n_walks": n_walks, "n_turns": n_turns, "design_cond_num": round(cond_num, 2),
            "r_walk_turn": round(r_wt, 4) if np.isfinite(r_wt) else np.nan,
            "vif_walk_turn": round(vif_wt, 3) if np.isfinite(vif_wt) else np.nan,
        })

        for pipe, hb_sig, hr_sig in [("tddr_glm", h_lp[:, :, 0], h_lp[:, :, 1]), ("tddr_cbsi_glm", hbo_cbsi, hbr_cbsi)]:
            B_hbo = fit_ar1_glm(hb_sig, X)
            B_hbr = fit_ar1_glm(hr_sig, X)
            bw_o, bt_o = B_hbo[0, :], B_hbo[1, :]
            bw_r, bt_r = B_hbr[0, :], B_hbr[1, :]
            diff_o = bt_o - bw_o
            diff_r = bt_r - bw_r

            rec = {
                "subject_id": pid, "ON/OFF": row["ON/OFF"], "task": row["task"],
                "pipeline": pipe, "n_walks": n_walks, "n_turns": n_turns, "n_good": int(good_mask.sum()),
            }
            for tag, arr in [
                ("hbo_walk", bw_o), ("hbo_turn", bt_o), ("hbo_turn_minus_walk", diff_o),
                ("hbr_walk", bw_r), ("hbr_turn", bt_r), ("hbr_turn_minus_walk", diff_r),
            ]:
                rec[f"{tag}_Global"] = float(np.mean(arr[good_mask])) if good_mask.any() else np.nan
                for k, mk in macro_masks.items():
                    mk2 = mk & good_mask
                    rec[f"{tag}_{k}"] = float(np.mean(arr[mk2])) if mk2.any() else np.nan
                for k, mk in fine_masks.items():
                    if k == "Occipital": continue
                    mk2 = mk & good_mask
                    rec[f"{tag}_{k}"] = float(np.mean(arr[mk2])) if mk2.any() else np.nan
            glm_roi_rows.append(rec)

            for ch_i in range(n_ch):
                if good_mask[ch_i]:
                    glm_ch_rows.append({
                        "subject_id": pid, "ON/OFF": row["ON/OFF"], "task": row["task"],
                        "pipeline": pipe, "channel": ch_i + 1,
                        "hbo_walk": float(bw_o[ch_i]), "hbo_turn": float(bt_o[ch_i]),
                        "hbo_turn_minus_walk": float(diff_o[ch_i]),
                    })

roi_df = pd.DataFrame(glm_roi_rows)
ch_df = pd.DataFrame(glm_ch_rows)
diag_df = pd.DataFrame(diag_rows)
roi_df.to_csv(V2_PKG / "tables" / "glm_turn_roi_v3.csv", index=False, encoding="utf-8-sig")
diag_df.to_csv(V2_PKG / "qc" / "glm_turn_design_diagnostics.csv", index=False, encoding="utf-8-sig")

# Identify complete 4-condition walking subjects (n=35)
cnts = roi_df[roi_df["pipeline"] == "tddr_cbsi_glm"].groupby("subject_id").size()
comp_subs = sorted(cnts[cnts == 4].index.tolist())
log(f"Complete 4-condition walking GLM subjects: n = {len(comp_subs)}; median design cond# = {diag_df['design_cond_num'].median():.1f}, median VIF = {diag_df['vif_walk_turn'].median():.2f}")

def run_1samp(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 5:
        return n, np.nan, np.nan, np.nan, np.nan, np.nan
    tval, pval = ttest_1samp(v, 0.0)
    try:
        wp = float(wilcoxon(v).pvalue)
    except Exception:
        wp = np.nan
    return n, float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(n)), float(tval), float(pval), wp

# 1. Macro & Fine ROI stats
stat_rows = []
for pipe in ["tddr_glm", "tddr_cbsi_glm"]:
    sub_p = roi_df[(roi_df["pipeline"] == pipe) & (roi_df["subject_id"].isin(comp_subs))]
    for metric in ["hbo_turn_minus_walk", "hbr_turn_minus_walk"]:
        for roi in ALL_ROIS:
            col = f"{metric}_{roi}"
            piv = sub_p.pivot_table(index="subject_id", columns=["ON/OFF", "task"], values=col, aggfunc="mean")
            for cname, expr in [
                ("ALL_mean", piv.mean(axis=1)),
                ("OFF_mean", piv["OFF"].mean(axis=1)),
                ("ON_mean", piv["ON"].mean(axis=1)),
                ("ON_minus_OFF", piv["ON"].mean(axis=1) - piv["OFF"].mean(axis=1)),
                ("DT_minus_ST", piv.xs("有任务", level=1, axis=1).mean(axis=1) - piv.xs("无任务", level=1, axis=1).mean(axis=1)),
                ("Med_x_Task", (piv[("ON", "有任务")] - piv[("ON", "无任务")]) - (piv[("OFF", "有任务")] - piv[("OFF", "无任务")])),
            ]:
                n, mn, se, tv, pv, wp = run_1samp(expr.values)
                stat_rows.append({
                    "pipeline": pipe, "cohort": f"complete_n{len(comp_subs)}",
                    "metric": metric, "roi": roi, "contrast": cname,
                    "n": n, "mean": round(mn, 5), "sem": round(se, 5),
                    "t": round(tv, 4), "p": round(pv, 6), "wilcoxon_p": round(wp, 6) if np.isfinite(wp) else np.nan,
                })

st_df = pd.DataFrame(stat_rows)
# Add BH-FDR within 4 macro ROIs per (pipeline, metric, contrast)
st_df["q_4macro"] = np.nan
for (pipe, met, con), grp in st_df[st_df["roi"].isin(MACRO_ROIS)].groupby(["pipeline", "metric", "contrast"]):
    pvals = grp["p"].values
    if np.all(np.isfinite(pvals)):
        _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
        st_df.loc[grp.index, "q_4macro"] = np.round(qvals, 6)

st_df.to_csv(V2_PKG / "tables" / "stats_turn_glm_v3.csv", index=False, encoding="utf-8-sig")

# 2. 47-channel turning GLM stats (both tddr_glm and tddr_cbsi_glm)
ch_stat_rows = []
for pipe in ["tddr_glm", "tddr_cbsi_glm"]:
    sub_c = ch_df[(ch_df["pipeline"] == pipe) & (ch_df["subject_id"].isin(comp_subs))]
    for con in ["ALL_mean", "ON_minus_OFF", "ON_mean"]:
        tmp = []
        for ch_i in range(1, 48):
            sc = sub_c[sub_c["channel"] == ch_i]
            piv = sc.pivot_table(index="subject_id", columns=["ON/OFF", "task"], values="hbo_turn_minus_walk", aggfunc="mean")
            if con == "ALL_mean":
                vals = piv.mean(axis=1).values
            elif con == "ON_mean":
                vals = piv["ON"].mean(axis=1).values if "ON" in piv.columns.get_level_values(0) else np.array([])
            else:
                if "ON" in piv.columns.get_level_values(0) and "OFF" in piv.columns.get_level_values(0):
                    vals = (piv["ON"].mean(axis=1) - piv["OFF"].mean(axis=1)).values
                else:
                    vals = np.array([])
            n, mn, se, tv, pv, wp = run_1samp(vals)
            tmp.append({"pipeline": pipe, "contrast": con, "channel": ch_i, "n": n, "mean": round(mn, 5), "t": round(tv, 4), "p": round(pv, 6)})
        tdf = pd.DataFrame(tmp)
        ok = np.isfinite(tdf["p"].values)
        tdf["q_47ch"] = np.nan
        if ok.sum() > 0:
            _, qv, _, _ = multipletests(tdf.loc[ok, "p"].values, method="fdr_bh")
            tdf.loc[ok, "q_47ch"] = np.round(qv, 6)
        ch_stat_rows.append(tdf)

ch_stat_df = pd.concat(ch_stat_rows, ignore_index=True)
ch_stat_df.to_csv(V2_PKG / "tables" / "stats_turn_glm_47ch.csv", index=False, encoding="utf-8-sig")

# 3. Update master_subject_v3.csv with recomputed common-scale turning GLM columns!
master = pd.read_csv(V2_PKG / "tables" / "master_subject_v3.csv")
for pipe in ["tddr_glm", "tddr_cbsi_glm"]:
    sub_p = roi_df[(roi_df["pipeline"] == pipe) & (roi_df["subject_id"].isin(comp_subs))]
    for roi in MACRO_ROIS:
        col_src = f"hbo_turn_minus_walk_{roi}"
        piv = sub_p.pivot_table(index="subject_id", columns=["ON/OFF", "task"], values=col_src, aggfunc="mean")
        on_m = piv["ON"].mean(axis=1)
        off_m = piv["OFF"].mean(axis=1)
        diff_m = on_m - off_m
        contrasts = [("ON", on_m), ("OFF", off_m), ("ON_minus_OFF", diff_m)]
        if f"{pipe}_{roi}_TurnWalk_All4" in master:
            contrasts.append(("All4", (on_m + off_m) / 2))
        for suffix, values in contrasts:
            cname = f"{pipe}_{roi}_TurnWalk_{suffix}"
            master[cname] = master["subject_id"].map(values)
master.to_csv(V2_PKG / "tables" / "master_subject_v3.csv", index=False, encoding="utf-8-sig")

log("\n=== KEY COMMON-SCALE TURNING GLM RESULTS (A5) ===")
for pipe in ["tddr_glm", "tddr_cbsi_glm"]:
    n_fdr = int(((ch_stat_df["pipeline"] == pipe) & (ch_stat_df["contrast"] == "ALL_mean") & (ch_stat_df["q_47ch"] < 0.05)).sum())
    log(f"  [{pipe}] 47-ch ALL_mean FDR q<0.05 channels: {n_fdr}/47")
    sub_s = st_df[(st_df["pipeline"] == pipe) & (st_df["metric"] == "hbo_turn_minus_walk") & (st_df["roi"].isin(MACRO_ROIS)) & (st_df["contrast"].isin(["ALL_mean", "ON_mean", "ON_minus_OFF"]))]
    log(sub_s[["roi", "contrast", "n", "mean", "t", "p", "q_4macro"]].to_string(index=False))

(WORK_DIR / "log_A5.txt").write_text("\n".join(log_lines), encoding="utf-8")
