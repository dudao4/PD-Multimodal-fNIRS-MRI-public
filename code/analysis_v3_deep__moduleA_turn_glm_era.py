from study_paths import configured_path
# -*- coding: utf-8 -*-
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

base_root = Path(configured_path('PD_WORK_ROOT', 'analysis'))
v2_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v2'))
v3_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v3_deep'))
a_root = v3_root / "moduleA_turn_glm"
fig_dir = v3_root / "figures"
a_root.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)

ev = pd.read_csv(base_root / "events_conditions.csv")
topo = pd.read_csv(v2_root / "roi_channels_v2.csv")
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


def canonical_hrf(fs, dur=32.0):
    t = np.arange(0, dur, 1.0 / fs)
    a1, b1, a2, b2, c = 6.0, 1.0, 16.0, 1.0, 1.0 / 6.0
    h = (t ** (a1 - 1) * (b1**a1) * np.exp(-b1 * t) / gamma_fn(a1)) - c * (
        t ** (a2 - 1) * (b2**a2) * np.exp(-b2 * t) / gamma_fn(a2)
    )
    mx = np.max(np.abs(h))
    return h / mx if mx > 0 else h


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
    """Fit 1-step Cochrane-Orcutt AR(1) prewhitened GLM for all channels simultaneously (Y: T x C, X: T x P)."""
    # Initial OLS
    B0, *_ = np.linalg.lstsq(X, Y, rcond=None)
    E = Y - X @ B0
    # Per-channel AR(1) rho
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


# Common ERA time grid: -3.0 to +10.0 s at 11 Hz (144 points)
ERA_GRID = np.linspace(-3.0, 10.0, 144)
ERA_BASE_MASK = ERA_GRID < 0.0

glm_roi_rows = []
glm_ch_rows = []
era_records = []  # store per-condition macro ROI ERA curves

for idx_row, row in walk_ev.iterrows():
    m = loadmat(
        Path(row["full_path"]),
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["RawData", "time", "stimulus"],
    )
    t = np.asarray(m["time"], float).ravel()
    t = t - t[0]
    fs = float(np.median(np.diff(t)) ** -1) if len(t) > 1 else 11.0
    I = np.stack(
        [np.asarray(m["RawData"].waveLenA, float), np.asarray(m["RawData"].waveLenB, float)],
        axis=-1,
    )

    # QC
    invalid_frac = np.mean(np.mean((I <= 0) | (~np.isfinite(I)), axis=0), axis=1)
    I2 = np.abs(I.copy())
    I2[I2 == 0] = np.finfo(float).eps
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

    # TDDR + MBLL
    odc = np.stack([_TDDR(od[:, :, w], fs) for w in range(2)], axis=-1)
    h = np.einsum("ij,tcj->tci", iEL, odc) * 1.0e-3 * 1.0e6

    # Low-pass 0.2 Hz for GLM (drift handled by DCT in GLM)
    sos_lp = sos_low(fs, 0.20, 3)
    h_lp = np.stack([sosfiltfilt(sos_lp, h[:, :, w], axis=0) for w in range(2)], axis=-1)

    # Bandpass 0.01-0.20 Hz for CBSI + ERA
    sos_bp = sos_band(fs, 0.01, 0.20, 3)
    h_bp = np.stack([sosfiltfilt(sos_bp, h[:, :, w], axis=0) for w in range(2)], axis=-1)
    hbo_cbsi, hbr_cbsi = apply_cbsi(h_bp[:, :, 0], h_bp[:, :, 1])

    walks, turns = parse_walk_turn_intervals(t, m["stimulus"])
    n_walks, n_turns = len(walks), len(turns)

    if n_walks >= 1 and n_turns >= 1:
        u_walk = np.zeros(len(t), float)
        u_turn = np.zeros(len(t), float)
        for ta, tb in walks:
            u_walk[(t >= ta) & (t <= tb)] = 1.0
        for ta, tb in turns:
            u_turn[(t >= ta) & (t <= tb)] = 1.0
        hrf = canonical_hrf(fs)
        x_walk = np.convolve(u_walk, hrf)[: len(t)]
        x_turn = np.convolve(u_turn, hrf)[: len(t)]
        # Normalize convolved regressors to unit peak so beta is directly in uM
        if np.max(x_walk) > 0:
            x_walk = x_walk / np.max(x_walk)
        if np.max(x_turn) > 0:
            x_turn = x_turn / np.max(x_turn)
        drift = build_dct_drift(len(t), fs, cutoff_hz=0.01)
        X = np.column_stack([x_walk, x_turn, drift])

        for pipe, hb_sig, hr_sig in [
            ("tddr_glm", h_lp[:, :, 0], h_lp[:, :, 1]),
            ("tddr_cbsi_glm", hbo_cbsi, hbr_cbsi),
        ]:
            B_hbo = fit_ar1_glm(hb_sig, X)
            B_hbr = fit_ar1_glm(hr_sig, X)
            bw_o, bt_o = B_hbo[0, :], B_hbo[1, :]
            bw_r, bt_r = B_hbr[0, :], B_hbr[1, :]
            diff_o = bt_o - bw_o
            diff_r = bt_r - bw_r

            rec = {
                "subject": row["subject"],
                "ON/OFF": row["ON/OFF"],
                "task": row["task"],
                "pipeline": pipe,
                "n_walks": n_walks,
                "n_turns": n_turns,
                "n_good": int(good_mask.sum()),
            }
            for tag, arr in [
                ("hbo_walk", bw_o),
                ("hbo_turn", bt_o),
                ("hbo_turn_minus_walk", diff_o),
                ("hbr_walk", bw_r),
                ("hbr_turn", bt_r),
                ("hbr_turn_minus_walk", diff_r),
            ]:
                rec[f"{tag}_Global"] = float(np.mean(arr[good_mask])) if good_mask.any() else np.nan
                for k, mk in macro_masks.items():
                    mk2 = mk & good_mask
                    rec[f"{tag}_{k}"] = float(np.mean(arr[mk2])) if mk2.any() else np.nan
                for k, mk in fine_masks.items():
                    if k == "Occipital":
                        continue
                    mk2 = mk & good_mask
                    rec[f"{tag}_{k}"] = float(np.mean(arr[mk2])) if mk2.any() else np.nan
            glm_roi_rows.append(rec)

            # Save 47-ch for tddr_glm & tddr_cbsi_glm
            for j in range(n_ch):
                glm_ch_rows.append(
                    {
                        "subject": row["subject"],
                        "ON/OFF": row["ON/OFF"],
                        "task": row["task"],
                        "pipeline": pipe,
                        "channel": int(topo["通道"].iloc[j]),
                        "fine_roi": topo["fine_roi"].iloc[j],
                        "hbo_walk": round(float(bw_o[j]), 5),
                        "hbo_turn": round(float(bt_o[j]), 5),
                        "hbo_turn_minus_walk": round(float(diff_o[j]), 5),
                        "hbr_turn_minus_walk": round(float(diff_r[j]), 5),
                        "good_channel": bool(good_mask[j]),
                    }
                )

        # ERA turning-locked waveforms (on 0.01-0.20 Hz TDDR HbO & HbR)
        valid_turn_onsets = [ta for ta, tb in turns if ta >= 3.0 and (ta + 10.0) <= t[-1]]
        if len(valid_turn_onsets) >= 1:
            era_item = {
                "subject": row["subject"],
                "ON/OFF": row["ON/OFF"],
                "task": row["task"],
                "n_turns_era": len(valid_turn_onsets),
            }
            for roi in MACRO_ROIS:
                mk = macro_masks[roi] & good_mask
                if not mk.any():
                    era_item[f"hbo_{roi}"] = np.full(len(ERA_GRID), np.nan)
                    era_item[f"hbr_{roi}"] = np.full(len(ERA_GRID), np.nan)
                    continue
                roi_o = np.mean(h_bp[:, mk, 0], axis=1)
                roi_r = np.mean(h_bp[:, mk, 1], axis=1)
                eps_o, eps_r = [], []
                for t0 in valid_turn_onsets:
                    vo = np.interp(t0 + ERA_GRID, t, roi_o)
                    vr = np.interp(t0 + ERA_GRID, t, roi_r)
                    vo = vo - np.mean(vo[ERA_BASE_MASK])
                    vr = vr - np.mean(vr[ERA_BASE_MASK])
                    eps_o.append(vo)
                    eps_r.append(vr)
                era_item[f"hbo_{roi}"] = np.mean(eps_o, axis=0)
                era_item[f"hbr_{roi}"] = np.mean(eps_r, axis=0)
            era_records.append(era_item)

    if (idx_row + 1) % 40 == 0:
        print(f"MODULE_A {idx_row+1} / {len(walk_ev)}", flush=True)

glm_df = pd.DataFrame(glm_roi_rows)
glm_ch_df = pd.DataFrame(glm_ch_rows)
glm_df.to_csv(a_root / "turn_glm_roi_148.csv", index=False, encoding="utf-8-sig")
glm_ch_df.to_csv(a_root / "turn_glm_channels_148.csv", index=False, encoding="utf-8-sig")

# Statistical inference on n=35 (all complete 4-cond) and n=32 (>=5 turns in all 4 conds)
def test_2x2_glm(df_sub, col, min_turns=1):
    piv = df_sub.pivot_table(index="subject", columns=["ON/OFF", "task"], values=col, aggfunc="mean")
    piv_nt = df_sub.pivot_table(index="subject", columns=["ON/OFF", "task"], values="n_turns", aggfunc="min")
    need = [("OFF", "无任务"), ("OFF", "有任务"), ("ON", "无任务"), ("ON", "有任务")]
    piv = piv[need].dropna()
    piv_nt = piv_nt.loc[piv.index, need]
    keep = (piv_nt >= min_turns).all(axis=1)
    piv = piv[keep]

    off_st, off_dt = piv[("OFF", "无任务")], piv[("OFF", "有任务")]
    on_st, on_dt = piv[("ON", "无任务")], piv[("ON", "有任务")]
    ctrs = {
        "Mean_All4": (off_st + off_dt + on_st + on_dt) / 4.0,
        "Mean_OFF": (off_st + off_dt) / 2.0,
        "Mean_ON": (on_st + on_dt) / 2.0,
        "ON_minus_OFF": ((on_st + on_dt) - (off_st + off_dt)) / 2.0,
        "Dual_minus_Single": ((off_dt + on_dt) - (off_st + on_st)) / 2.0,
        "Interaction_ONxTask": (on_dt - on_st) - (off_dt - off_st),
    }
    out = {}
    for k, vec in ctrs.items():
        v = vec.to_numpy()
        tr = ttest_1samp(v, 0.0)
        wp = float(wilcoxon(v).pvalue) if np.any(v != 0) else 1.0
        sd = float(np.std(v, ddof=1))
        out[k] = dict(
            n=len(v),
            mean=round(float(np.mean(v)), 5),
            se=round(sd / np.sqrt(len(v)), 5),
            t=round(float(tr.statistic), 4),
            p_t=round(float(tr.pvalue), 6),
            dz=round(float(np.mean(v) / sd), 4) if sd > 0 else np.nan,
            p_wilcoxon=round(wp, 6),
        )
    return out


stat_rows = []
for pipe, pgrp in glm_df.groupby("pipeline", sort=False):
    for min_t, cohort_lbl in [(1, "complete_n35"), (5, "strict5turns_n32")]:
        for target in ["hbo_turn_minus_walk", "hbr_turn_minus_walk", "hbo_turn"]:
            for roi in ALL_ROIS:
                col = f"{target}_{roi}"
                res = test_2x2_glm(pgrp, col, min_turns=min_t)
                for cname, st in res.items():
                    stat_rows.append(
                        {
                            "pipeline": pipe,
                            "cohort": cohort_lbl,
                            "target": target,
                            "roi": roi,
                            "contrast": cname,
                            **st,
                        }
                    )

st_df = pd.DataFrame(stat_rows)
st_df["q_bh_macro"] = np.nan
st_df["q_bh_fine"] = np.nan
for (pipe, coh, tgt, cname), idx in st_df.groupby(["pipeline", "cohort", "target", "contrast"]).groups.items():
    sub = st_df.loc[idx]
    m_idx = sub[sub["roi"].isin(MACRO_ROIS)].index
    if len(m_idx) == 4 and st_df.loc[m_idx, "p_t"].notna().all():
        st_df.loc[m_idx, "q_bh_macro"] = np.round(multipletests(st_df.loc[m_idx, "p_t"], method="fdr_bh")[1], 6)
    f_idx = sub[sub["roi"].isin(FINE_ROIS)].index
    if len(f_idx) == 7 and st_df.loc[f_idx, "p_t"].notna().all():
        st_df.loc[f_idx, "q_bh_fine"] = np.round(multipletests(st_df.loc[f_idx, "p_t"], method="fdr_bh")[1], 6)

st_df.to_csv(a_root / "stats_turn_glm_v3.csv", index=False, encoding="utf-8-sig")

# 47-channel spatial stats for tddr_glm (hbo_turn_minus_walk)
ch_rows = []
sub_ch = glm_ch_df[(glm_ch_df["pipeline"] == "tddr_glm") & (glm_ch_df["good_channel"] == True)]
for ch_id in sorted(topo["通道"].unique()):
    cgrp = sub_ch[sub_ch["channel"] == ch_id]
    piv = cgrp.pivot_table(index="subject", columns=["ON/OFF", "task"], values="hbo_turn_minus_walk", aggfunc="mean")
    need = [("OFF", "无任务"), ("OFF", "有任务"), ("ON", "无任务"), ("ON", "有任务")]
    if not all(c in piv.columns for c in need):
        continue
    piv = piv[need].dropna()
    trow = topo[topo["通道"] == ch_id].iloc[0]
    for cname, vec in [
        ("Mean_All4", piv.mean(axis=1)),
        ("Mean_OFF", (piv[("OFF", "无任务")] + piv[("OFF", "有任务")]) / 2.0),
        ("ON_minus_OFF", ((piv[("ON", "无任务")] + piv[("ON", "有任务")]) - (piv[("OFF", "无任务")] + piv[("OFF", "有任务")])) / 2.0),
    ]:
        v = vec.to_numpy()
        tr = ttest_1samp(v, 0.0)
        ch_rows.append(
            {
                "channel": int(ch_id),
                "x_mid": float(trow["x_mid"]),
                "y_mid": float(trow["y_mid"]),
                "fine_roi": trow["fine_roi"],
                "contrast": cname,
                "n": len(v),
                "mean": round(float(np.mean(v)), 5),
                "t": round(float(tr.statistic), 4),
                "p_t": round(float(tr.pvalue), 6),
            }
        )
ch_st_df = pd.DataFrame(ch_rows)
ch_st_df["q_bh_47ch"] = np.nan
for cname, idx in ch_st_df.groupby("contrast").groups.items():
    ch_st_df.loc[idx, "q_bh_47ch"] = np.round(multipletests(ch_st_df.loc[idx, "p_t"], method="fdr_bh")[1], 6)
ch_st_df.to_csv(a_root / "stats_turn_glm_47ch.csv", index=False, encoding="utf-8-sig")

# Fig A1: Turning-locked ERA Waveforms (HbO & HbR across 4 Macro ROIs & 4 walking conditions)
era_df = pd.DataFrame(era_records)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True, sharey=True)
cond_styles = [
    ("OFF", "无任务", "OFF-Single", "#4a5568"),
    ("OFF", "有任务", "OFF-Dual", "#2b6cb0"),
    ("ON", "无任务", "ON-Single", "#e07a5f"),
    ("ON", "有任务", "ON-Dual", "#c1121f"),
]
for ax, roi in zip(axes.ravel(), MACRO_ROIS):
    for tp, tk, lbl, col in cond_styles:
        sub = era_df[(era_df["ON/OFF"] == tp) & (era_df["task"] == tk)]
        mat_o = np.vstack(sub[f"hbo_{roi}"].to_list())
        mat_r = np.vstack(sub[f"hbr_{roi}"].to_list())
        mo = np.nanmean(mat_o, axis=0)
        so = np.nanstd(mat_o, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(mat_o), axis=0))
        mr_m = np.nanmean(mat_r, axis=0)
        ax.plot(ERA_GRID, mo, color=col, lw=2.0, label=f"{lbl} HbO")
        ax.fill_between(ERA_GRID, mo - so, mo + so, color=col, alpha=0.14)
        ax.plot(ERA_GRID, mr_m, color=col, lw=1.1, ls="--", alpha=0.7)
    ax.axvline(0, color="black", ls=":", lw=1.1)
    ax.axvspan(0, 3.4, color="#edf2f7", alpha=0.6, zorder=0)
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_title(f"{roi} (Solid = HbO, Dashed = HbR; Shaded = Median 3.4s Turn)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time from 180° Turn Onset (s)")
    ax.set_ylabel("ΔConc (µM)")
axes[0, 0].legend(fontsize=8, loc="upper right", ncol=2)
fig.suptitle("Event-Locked 180° Turning Hemodynamic Response Waveforms (TDDR 0.01-0.20 Hz, N=35)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_dir / "fig_A1_turn_era_waveforms.png", dpi=180)
plt.close(fig)

# Fig A2: 47-ch Turn > Walk spatial topoplot
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
panels = [
    ("Mean_All4", "180° Turn > Straight Walk (All 4 Conds)"),
    ("Mean_OFF", "180° Turn > Straight Walk (OFF State)"),
    ("ON_minus_OFF", "Levodopa Effect on Turn−Walk (ON − OFF)"),
]
for ax, (cname, title) in zip(axes, panels):
    sub = ch_st_df[ch_st_df["contrast"] == cname]
    px = 40.0 - sub["x_mid"].to_numpy()
    py = 45.0 - sub["y_mid"].to_numpy()
    sc = ax.scatter(px, py, c=sub["t"].to_numpy(), cmap="RdBu_r", vmin=-4.5, vmax=4.5, s=260, edgecolors="k", lw=0.8, zorder=3)
    for _, r in sub.iterrows():
        sig = "**" if r["q_bh_47ch"] < 0.05 else ("*" if r["p_t"] < 0.05 else "")
        ax.text(40.0 - r["x_mid"], 45.0 - r["y_mid"], f"{int(r['channel'])}{sig}", ha="center", va="center", fontsize=6.5, fontweight="bold" if sig else "normal", zorder=4)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlim(8, 32)
    ax.set_ylim(7, 38)
    ax.axvline(20, color="gray", ls="--", lw=0.7, alpha=0.6)
    ax.text(20, 37.2, "前 Anterior (PFC)", ha="center", va="top", fontsize=9)
    ax.text(20, 7.6, "后 Posterior (Occipital)", ha="center", va="bottom", fontsize=9)
    ax.text(8.6, 22.5, "左 L", ha="left", va="center", fontsize=9, color="#1f77b4", fontweight="bold")
    ax.text(31.4, 22.5, "右 R", ha="right", va="center", fontsize=9, color="#d62728", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
cbar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
cbar.set_label("t-statistic (* p<0.05, ** 47-ch FDR q<0.05)", fontsize=10)
fig.suptitle("47-Channel Variable-Duration HRF-GLM: 180° Turning vs Straight Walking (HbO)", fontsize=12, fontweight="bold")
fig.savefig(fig_dir / "fig_A2_47ch_turn_vs_walk_topo.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print("=== MODULE A: TURN vs STRAIGHT WALK (hbo_turn_minus_walk, complete_n35) ===")
v1 = st_df[(st_df["cohort"] == "complete_n35") & (st_df["target"] == "hbo_turn_minus_walk") & (st_df["roi"].isin(["Global"] + MACRO_ROIS)) & (st_df["contrast"].isin(["Mean_All4", "Mean_OFF", "Mean_ON", "ON_minus_OFF", "Dual_minus_Single", "Interaction_ONxTask"]))]
print(v1[["pipeline", "roi", "contrast", "mean", "t", "p_t", "q_bh_macro", "p_wilcoxon"]].to_string(index=False))

print("\n=== MODULE A: HbR MIRROR CHECK (hbr_turn_minus_walk, tddr_glm, complete_n35) ===")
v2 = st_df[(st_df["pipeline"] == "tddr_glm") & (st_df["cohort"] == "complete_n35") & (st_df["target"] == "hbr_turn_minus_walk") & (st_df["roi"].isin(["Global"] + MACRO_ROIS)) & (st_df["contrast"].isin(["Mean_All4", "Mean_OFF", "ON_minus_OFF"]))]
print(v2[["roi", "contrast", "mean", "t", "p_t", "q_bh_macro"]].to_string(index=False))

print("\n=== MODULE A: 47-CH FDR SIGNIFICANT CHANNELS (Turn > Walk, Mean_All4) ===")
sig_ch = ch_st_df[(ch_st_df["contrast"] == "Mean_All4") & (ch_st_df["q_bh_47ch"] < 0.05)].sort_values("p_t")
print(f"Total 47-ch FDR q<0.05 channels: {len(sig_ch)}")
print(sig_ch[["channel", "fine_roi", "mean", "t", "p_t", "q_bh_47ch"]].head(15).to_string(index=False))
