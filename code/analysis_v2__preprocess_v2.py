from study_paths import configured_path
# -*- coding: utf-8 -*-
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from mne.preprocessing.nirs._tddr import _TDDR

warnings.filterwarnings("ignore")

base_root = Path(configured_path('PD_WORK_ROOT', 'analysis'))
out_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v2'))
out_root.mkdir(parents=True, exist_ok=True)
(out_root / "figures").mkdir(exist_ok=True)
(out_root / "roi_timeseries").mkdir(exist_ok=True)

events = pd.read_csv(base_root / "events_conditions.csv")
topo = pd.read_csv(out_root / "roi_channels_v2.csv")
n_ch = len(topo)
assert len(events) == 296 and n_ch == 47

MACRO_ROIS = ["PFC", "Motor", "Parietal", "Occipital"]
FINE_ROIS = ["PFC_R", "PFC_L", "Motor_R", "Motor_L", "Parietal_R", "Parietal_L", "Occipital"]

macro_masks = {k: (topo["macro_roi"] == k).to_numpy() for k in MACRO_ROIS}
fine_masks = {k: (topo["fine_roi"] == k).to_numpy() for k in FINE_ROIS}

# MNE 1.9 absorption matrix at 730/850 nm; distance 0.03 m; DPF 6.0
abs_coef = np.array([[89.817, 253.83666], [243.6574, 159.210996]], float)
dist_m = 0.03
dpf = 6.0
iEL = np.linalg.pinv(abs_coef * dist_m * dpf)


def sos_band(fs, lo, hi, order=3):
    return butter(order, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="bandpass", output="sos")


def finite_corr(a, b):
    if a.size < 5 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    c = np.corrcoef(a, b)[0, 1]
    return float(c) if np.isfinite(c) else np.nan


def apply_car(arr, good_mask):
    """Per-frame spatial median subtraction across good channels."""
    out = arr.copy()
    if good_mask.sum() >= 3:
        ref = np.median(arr[:, good_mask], axis=1, keepdims=True)
        out = arr - ref
    return out


def apply_cbsi(hbo, hbr):
    """Correlation-Based Signal Improvement (Cui et al., 2010) per channel."""
    hbo_c = np.empty_like(hbo)
    hbr_c = np.empty_like(hbr)
    for j in range(hbo.shape[1]):
        x = hbo[:, j] - np.mean(hbo[:, j])
        y = hbr[:, j] - np.mean(hbr[:, j])
        sx = np.std(x)
        sy = np.std(y)
        if sy > 1e-12 and sx > 1e-12:
            alpha = sx / sy
            x0 = 0.5 * (x - alpha * y)
            y0 = -x0 / alpha
            hbo_c[:, j] = x0
            hbr_c[:, j] = y0
        else:
            hbo_c[:, j] = x
            hbr_c[:, j] = y
    return hbo_c, hbr_c


def extract_walking_onset(t, stimulus, is_walking):
    """Return (t_first, n_col0, n_col1, onset_used, base_mask, task_mask)."""
    base_fix = t < 10.0
    task_fix = (t >= 10.0) & (t < 100.0)
    if not is_walking:
        return np.nan, 0, 0, False, base_fix, task_fix
    st = np.asarray(stimulus)
    n_c0, n_c1 = 0, 0
    nz_times = []
    if st.ndim == 2 and st.shape[0] == len(t):
        idx0 = np.where(st[:, 0] != 0)[0]
        n_c0 = len(idx0)
        if n_c0 > 0:
            nz_times.append(float(t[idx0[0]]))
        if st.shape[1] >= 2:
            idx1 = np.where(st[:, 1] != 0)[0]
            n_c1 = len(idx1)
            if n_c1 > 0:
                nz_times.append(float(t[idx1[0]]))
    elif st.ndim == 1 and st.shape[0] == len(t):
        idx0 = np.where(st != 0)[0]
        n_c0 = len(idx0)
        if n_c0 > 0:
            nz_times.append(float(t[idx0[0]]))

    if not nz_times:
        return np.nan, n_c0, n_c1, False, base_fix, task_fix

    t_first = min(nz_times)
    dur = float(t[-1])
    if t_first >= 5.0 and (dur - t_first) >= 60.0:
        b_lo = max(0.0, t_first - 10.0)
        t_hi = min(dur, t_first + 90.0)
        base_on = (t >= b_lo) & (t < t_first)
        task_on = (t >= t_first) & (t < t_hi)
        if base_on.sum() >= 30 and task_on.sum() >= 300:
            return t_first, n_c0, n_c1, True, base_on, task_on
    return t_first, n_c0, n_c1, False, base_fix, task_fix


def summarize_window(hbo, hbr, base_mask, task_mask, good_mask):
    hb_b = np.mean(hbo[base_mask], axis=0) if base_mask.any() else np.zeros(n_ch)
    hr_b = np.mean(hbr[base_mask], axis=0) if base_mask.any() else np.zeros(n_ch)
    hb_t = np.mean(hbo[task_mask], axis=0) - hb_b
    hr_t = np.mean(hbr[task_mask], axis=0) - hr_b
    res = {
        "hbo_Global": float(np.mean(hb_t[good_mask])) if good_mask.any() else np.nan,
        "hbr_Global": float(np.mean(hr_t[good_mask])) if good_mask.any() else np.nan,
    }
    for k, mk in macro_masks.items():
        m = mk & good_mask
        res[f"hbo_{k}"] = float(np.mean(hb_t[m])) if m.any() else np.nan
        res[f"hbr_{k}"] = float(np.mean(hr_t[m])) if m.any() else np.nan
    for k, mk in fine_masks.items():
        if k == "Occipital":
            continue
        m = mk & good_mask
        res[f"hbo_{k}"] = float(np.mean(hb_t[m])) if m.any() else np.nan
        res[f"hbr_{k}"] = float(np.mean(hr_t[m])) if m.any() else np.nan
    return res, hb_t, hr_t


act_rows = []
ch_rows = []
event_rows = []

for i, row in events.iterrows():
    path = Path(row["full_path"])
    m = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["RawData", "time", "stimulus"],
    )
    t = np.asarray(m["time"], float).ravel()
    t = t - t[0]
    I = np.stack(
        [np.asarray(m["RawData"].waveLenA, float), np.asarray(m["RawData"].waveLenB, float)],
        axis=-1,
    )
    fs = float(np.median(np.diff(t)) ** -1) if len(t) > 1 else 11.0

    # Raw QC (identical criteria to Sub-project 1 baseline)
    invalid = np.mean((I <= 0) | (~np.isfinite(I)), axis=0)
    invalid_frac = np.mean(invalid, axis=1)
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
        thr = med + 5 * 1.4826 * mad
        mr.append(np.mean(np.abs(d) > thr, axis=0))
    motion_ratio = np.max(np.vstack(mr), axis=0)
    good_mask = ~((sci < 0.2) | (motion_ratio > 0.20) | (invalid_frac > 0.05))

    # TDDR + MBLL
    odc = od.copy()
    for w in range(2):
        odc[:, :, w] = _TDDR(od[:, :, w], fs)
    h = np.einsum("ij,tcj->tci", iEL, odc) * 1.0e-3 * 1.0e6

    # Bandpass 0.01-0.1 Hz (primary) and 0.005-0.1 Hz (low-cut sensitivity)
    sos_01 = sos_band(fs, 0.01, 0.1, 3)
    h_01 = np.stack([sosfiltfilt(sos_01, h[:, :, w], axis=0) for w in range(2)], axis=-1)
    hbo_base_sig, hbr_base_sig = h_01[:, :, 0], h_01[:, :, 1]

    sos_005 = sos_band(fs, 0.005, 0.1, 3)
    h_005 = np.stack([sosfiltfilt(sos_005, h[:, :, w], axis=0) for w in range(2)], axis=-1)
    hbo_005, hbr_005 = h_005[:, :, 0], h_005[:, :, 1]

    # CAR & CBSI branches on 0.01-0.1 Hz
    hbo_car = apply_car(hbo_base_sig, good_mask)
    hbr_car = apply_car(hbr_base_sig, good_mask)
    hbo_cbsi, hbr_cbsi = apply_cbsi(hbo_base_sig, hbr_base_sig)

    # Time windows
    base_fix = t < 10.0
    task_fix = (t >= 10.0) & (t < 100.0)
    task_early = (t >= 10.0) & (t < 55.0)
    task_late = (t >= 55.0) & (t < 100.0)
    t_first, n_c0, n_c1, onset_used, base_on, task_on = extract_walking_onset(
        t, m["stimulus"], row["posture"] == "行走"
    )

    event_rows.append(
        {
            "row_idx": i,
            "subject": row["subject"],
            "ON/OFF": row["ON/OFF"],
            "posture": row["posture"],
            "task": row["task"],
            "duration_s": round(float(t[-1]), 2),
            "t_first_marker_s": round(float(t_first), 2) if np.isfinite(t_first) else np.nan,
            "n_marker_col0": n_c0,
            "n_marker_col1": n_c1,
            "onset_locked_used": onset_used,
            "n_good_channels": int(good_mask.sum()),
        }
    )

    meta = {
        "row_idx": i,
        "subject": row["subject"],
        "ON/OFF": row["ON/OFF"],
        "posture": row["posture"],
        "task": row["task"],
        "condition": row["condition"],
        "recording_template": row["recording_template"],
        "is_other_protocol": bool(row["is_other_protocol"]),
        "is_cross_day_subject": bool(row["is_cross_day_subject"]),
        "n_good_channels": int(good_mask.sum()),
        "onset_locked_used": onset_used,
    }

    # Evaluate (pipeline, window) combinations
    combos = [
        ("baseline_tddr", "fixed_10_100s", hbo_base_sig, hbr_base_sig, base_fix, task_fix, True),
        ("tddr_car", "fixed_10_100s", hbo_car, hbr_car, base_fix, task_fix, True),
        ("tddr_cbsi", "fixed_10_100s", hbo_cbsi, hbr_cbsi, base_fix, task_fix, True),
        ("tddr_lp005", "fixed_10_100s", hbo_005, hbr_005, base_fix, task_fix, False),
        ("baseline_tddr", "onset_locked", hbo_base_sig, hbr_base_sig, base_on, task_on, False),
        ("baseline_tddr", "early_10_55s", hbo_base_sig, hbr_base_sig, base_fix, task_early, False),
        ("baseline_tddr", "late_55_100s", hbo_base_sig, hbr_base_sig, base_fix, task_late, False),
    ]

    for pipe, win, hb_sig, hr_sig, b_mk, t_mk, save_ch in combos:
        res, hb_t, hr_t = summarize_window(hb_sig, hr_sig, b_mk, t_mk, good_mask)
        rec = dict(meta)
        rec["pipeline"] = pipe
        rec["window"] = win
        for k, v in res.items():
            rec[k] = round(v, 6) if np.isfinite(v) else np.nan
        act_rows.append(rec)

        if save_ch:
            for j in range(n_ch):
                ch_rows.append(
                    {
                        "subject": row["subject"],
                        "ON/OFF": row["ON/OFF"],
                        "posture": row["posture"],
                        "task": row["task"],
                        "pipeline": pipe,
                        "channel": int(topo["通道"].iloc[j]),
                        "macro_roi": topo["macro_roi"].iloc[j],
                        "fine_roi": topo["fine_roi"].iloc[j],
                        "hbo_uM": round(float(hb_t[j]), 6),
                        "hbr_uM": round(float(hr_t[j]), 6),
                        "good_channel": bool(good_mask[j]),
                    }
                )

    # Save cleaned 7-ROI HbO time series (10-100s) for Sub-project 4 connectivity
    roi_ts = {}
    for k in FINE_ROIS:
        mk = fine_masks[k] & good_mask
        if mk.any():
            ts = np.mean(hbo_base_sig[:, mk], axis=1)
            ts = ts - np.mean(ts[base_fix]) if base_fix.any() else ts
            roi_ts[k] = ts[task_fix].astype(np.float32)
        else:
            roi_ts[k] = np.full(int(task_fix.sum()), np.nan, dtype=np.float32)
    np.savez_compressed(
        out_root / "roi_timeseries" / f"cond_{i:03d}.npz",
        fs=np.float32(fs),
        **roi_ts,
    )

    if (i + 1) % 50 == 0:
        print(f"PREPROCESS_V2 {i+1} / {len(events)}", flush=True)

pd.DataFrame(act_rows).to_csv(out_root / "activation_v2.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ch_rows).to_csv(out_root / "channel_activation_v2.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(event_rows).to_csv(out_root / "event_window_audit.csv", index=False, encoding="utf-8-sig")
print("DONE PREPROCESS_V2", len(act_rows), len(ch_rows), len(event_rows))
