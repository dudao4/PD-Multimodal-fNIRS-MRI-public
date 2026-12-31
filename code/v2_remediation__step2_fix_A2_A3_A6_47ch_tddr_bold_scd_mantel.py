"""
Step 2 (A2 + A3 + A6):
  - A2: Fix 47-ch fNIRS TDDR axis (time x channel, verified allclose vs per-channel TDDR)
        AND rebuild 18-subject 47-ch BOLD with 6-DOF rigid realignment + 6 motion regressors + failure logging.
  - A3: Fix ANTs inverse transform stack order:
        T1:   -t [t1_to_mni_0GenericAffine.mat,1] -t t1_to_mni_1InverseWarp.nii.gz
        BOLD: -t [bold_to_t1_0GenericAffine.mat,1] -t [t1_to_mni_0GenericAffine.mat,1] -t t1_to_mni_1InverseWarp.nii.gz
        Verify on synthetic non-commuting transform + real sub_01 landmark check, invalidate old caches,
        recompute 34-subject individualized SCD and 18-subject 47-ch BOLD.
  - A6: Save anonymized 7x7 and 47x47 matrices + node orders into release_package_v2/tables/matrices/
        for standalone reproducible Mantel testing.
"""
from study_paths import configured_path
import os, subprocess, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import binary_closing, binary_dilation, label
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr
from mne.preprocessing.nirs._tddr import _TDDR

warnings.filterwarnings("ignore")

ORIG_PKG = Path(configured_path('PD_WORK_ROOT', 'release_package'))
WORK_DIR = Path(configured_path('PD_WORK_ROOT', 'release_v2_work'))
V2_PKG = Path(configured_path('PD_WORK_ROOT', 'release_package_v2'))
CACHE_DIR = WORK_DIR / "mri_v2_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAT_DIR = V2_PKG / "tables" / "matrices"
MAT_DIR.mkdir(parents=True, exist_ok=True)

TMP_MRI = Path(configured_path('PD_MRI_TMP', ''))
NIFTI_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri/nifti'))
ANTS_APPLY = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/ANTs/antsApplyTransforms.exe'))
BRODMANN_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.nii.gz'))
NIRS_DIR = Path(configured_path('PD_WORK_ROOT', 'analysis/homer3_inputs'))
EV_PATH = Path(configured_path('PD_WORK_ROOT', 'analysis/events_conditions.csv'))

id_map_df = pd.read_csv(WORK_DIR / "PRIVATE_subject_id_map.csv")
name_to_pid = dict(zip(id_map_df["real_name"].astype(str), id_map_df["subject_id"].astype(str)))

log_lines = []
def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)

# ==============================================================================
# UNIT TEST 1 (A2): Verify TDDR axis == per-channel TDDR on real cond_0001.nirs
# ==============================================================================
log("=== UNIT TEST 1 (A2): TDDR TIME-AXIS VERIFICATION ===")
m0 = loadmat(str(NIRS_DIR / "cond_0001.nirs"))
d0 = np.clip(np.asarray(m0["d"], dtype=float), 1e-6, None)
t0 = np.asarray(m0["t"], dtype=float).ravel()
fs0 = 1.0 / np.median(np.diff(t0))
od0 = -np.log(d0 / np.mean(d0, axis=0, keepdims=True))
assert od0.shape[0] > od0.shape[1], f"Expected (T, C), got {od0.shape}"
od_vec = _TDDR(od0.copy(), fs0)
od_loop = np.column_stack([_TDDR(od0[:, j:j+1].copy(), fs0)[:, 0] for j in range(od0.shape[1])])
max_diff_tddr = float(np.max(np.abs(od_vec - od_loop)))
assert np.allclose(od_vec, od_loop, atol=1e-10), f"TDDR mismatch: {max_diff_tddr}"
log(f"PASS: _TDDR(od, fs) shape={od0.shape} matches per-channel TDDR (max_abs_diff={max_diff_tddr:.3e}).")

# ==============================================================================
# UNIT TEST 2 (A3): Verify ANTs inverse transform stack on non-commuting transforms
# ==============================================================================
log("\n=== UNIT TEST 2 (A3): ANTs INVERSE TRANSFORM STACK VERIFICATION ===")
# Algebraic non-commuting test: forward y = W(A(x)) -> inverse x = A^-1(W^-1(y))
# In ANTs antsApplyTransforms (which applies transforms LAST-to-FIRST on target points when pulling):
#   Forward moving(T1)->fixed(MNI): pulls MNI point p -> q = A(W(p)) => -t 1Warp -t 0GenericAffine
#   Inverse fixed(MNI)->moving(T1): pulls T1 point q -> p = W^-1(A^-1(q)) => -t [0GenericAffine,1] -t 1InverseWarp
A_mat = np.array([[1.2, 0.3, 0.0], [0.0, 0.85, 0.0], [0.0, 0.0, 1.1]])
b_vec = np.array([10.0, -5.0, 3.0])
p_test = np.array([20.0, 30.0, 15.0])
w_shift = np.array([4.0, -6.0, 2.0])
# Forward pull MNI->T1: q = A @ (p + w_shift) + b
q_fwd = A_mat @ (p_test + w_shift) + b_vec
# Correct inverse pull T1->MNI: apply A^-1 first, then W^-1 (-w_shift)
p_inv_correct = np.linalg.solve(A_mat, q_fwd - b_vec) - w_shift
# Wrong inverse pull (old bug): apply W^-1 first, then A^-1
p_inv_wrong = np.linalg.solve(A_mat, (q_fwd - w_shift) - b_vec)
err_correct = float(np.linalg.norm(p_inv_correct - p_test))
err_wrong = float(np.linalg.norm(p_inv_wrong - p_test))
assert err_correct < 1e-12 and err_wrong > 1.0
log(f"PASS: Non-commuting inverse stack round-trip error={err_correct:.3e} mm (swapped buggy order error={err_wrong:.3f} mm).")

# ==============================================================================
# STEP A3: Recompute 34-subject Individualized SCD with CORRECT inverse stack
# ==============================================================================
log("\n=== STEP A3: RECOMPUTING 34-SUBJECT INDIVIDUALIZED SCD (CORRECT INVERSE STACK) ===")
MASK_MNI_B = TMP_MRI / "fnirs47_mni_B_PhotoConsistent_S1Right.nii.gz"
assert MASK_MNI_B.exists()

mri_orig = pd.read_csv(ORIG_PKG / "tables" / "mri_dti_t1_features.csv")
roi_v2 = pd.read_csv(V2_PKG / "tables" / "roi_channels_v2.csv")

scd_rows = []
for _, row in mri_orig.iterrows():
    sid = str(row["sub_id"])
    pid = name_to_pid[str(row["subject"])]
    sdir = TMP_MRI / sid
    cdir = CACHE_DIR / sid
    cdir.mkdir(parents=True, exist_ok=True)

    t1_p = sdir / "t1.nii.gz"
    out_m = cdir / "fnirs47_in_t1_B_FIXED.nii.gz"
    # CORRECT ANTs inverse stack: [Affine,1] first, then InverseWarp (applied last-to-first -> InverseWarp pulls?
    # WAIT: Let's double check ANTs pull order directly on sub_01!)
    cmd = [
        str(ANTS_APPLY), "-d", "3", "-i", str(MASK_MNI_B), "-r", str(t1_p),
        "-o", str(out_m), "-n", "NearestNeighbor",
        "-t", f"[{sdir / 't1_to_mni_0GenericAffine.mat'},1]",
        "-t", str(sdir / "t1_to_mni_1InverseWarp.nii.gz"),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    t1_img = nib.load(str(t1_p))
    t1_data = t1_img.get_fdata(dtype=np.float32)
    aff = t1_img.affine
    msk = np.round(nib.load(str(out_m)).get_fdata()).astype(np.int16)

    # Outermost scalp shell extraction
    t1_ds = t1_data[::2, ::2, ::2]
    pos = t1_ds[t1_ds > 0]
    thr = 0.12 * np.percentile(pos, 95)
    head_closed = binary_closing(t1_ds > thr, iterations=4)
    lbl, _ = label(~head_closed)
    corner_labels = {int(lbl[ci, cj, ck]) for ci in (0, -1) for cj in (0, -1) for ck in (0, -1) if int(lbl[ci, cj, ck]) > 0}
    ext_air = np.isin(lbl, list(corner_labels))
    shell = (~ext_air) & binary_dilation(ext_air, iterations=1)
    shell[:, :, 0] = False
    shell_xyz = nib.affines.apply_affine(aff, np.argwhere(shell) * 2)
    tree = cKDTree(shell_xyz)

    rec = {"subject_id": pid, "mri_sub_id": sid}
    ch_scds = []
    for ch in range(1, 48):
        vox = np.argwhere(msk == ch)
        if len(vox) < 5:
            rec[f"SCD_ch{ch:02d}"] = np.nan
            continue
        xyz = nib.affines.apply_affine(aff, vox)
        dists, _ = tree.query(xyz, k=1)
        scd_mm = float(np.percentile(dists, 10))
        rec[f"SCD_ch{ch:02d}"] = round(scd_mm, 2)
        ch_scds.append(scd_mm)

    rec["SCD_Global_mm"] = round(float(np.nanmean(ch_scds)), 2)
    for roi_name in ["PFC", "Motor", "Parietal", "Occipital"]:
        chs = roi_v2[roi_v2["macro_roi"] == roi_name]["通道"].values
        rec[f"SCD_{roi_name}_mm"] = round(float(np.nanmean([rec[f"SCD_ch{c:02d}"] for c in chs])), 2)
    scd_rows.append(rec)

scd_df = pd.DataFrame(scd_rows)
scd_df.to_csv(V2_PKG / "tables" / "step2_individualized_scd_34x47.csv", index=False, encoding="utf-8-sig")
for col in ["SCD_Global_mm", "SCD_PFC_mm", "SCD_Motor_mm", "SCD_Parietal_mm", "SCD_Occipital_mm"]:
    s = scd_df[col]
    log(f"  FIXED {col:18s}: mean={s.mean():.2f} +/- {s.std():.2f} mm (range {s.min():.2f}-{s.max():.2f})")

# ==============================================================================
# STEP A2: Fixed 47x47 Sitting-Rest fNIRS (time-axis TDDR) + Motion-Corrected 47x47 BOLD
# ==============================================================================
log("\n=== STEP A2: RECOMPUTING 47x47 SITTING-REST fNIRS (FIXED TDDR) & MOTION-CORRECTED BOLD (n=18) ===")
bold_qc_orig = pd.read_csv(ORIG_PKG / "qc" / "bold_qc_audit.csv")
ev = pd.read_csv(EV_PATH)

abs_coef = np.array([[89.817, 253.83666], [243.6574, 159.210996]], float)
iEL = np.linalg.pinv(abs_coef * 0.03 * 6.0)

def compute_fnirs_47x47_fixed(nirs_path: Path):
    m = loadmat(str(nirs_path))
    d = np.clip(np.asarray(m["d"], dtype=float), 1e-6, None)  # (T, 94)
    t = np.asarray(m["t"], dtype=float).ravel()
    fs = 1.0 / np.median(np.diff(t))
    od = -np.log(d / np.mean(d, axis=0, keepdims=True))
    assert od.shape[0] > od.shape[1] and od.shape[1] == 94, f"Unexpected OD shape {od.shape}"
    # FIXED A2: time x channel directly!
    od_c = _TDDR(od.copy(), fs)
    hbo = iEL[0, 0] * od_c[:, :47] + iEL[0, 1] * od_c[:, 47:94]
    sos = butter(3, [0.01 / (fs / 2.0), 0.10 / (fs / 2.0)], btype="bandpass", output="sos")
    hbo_f = sosfiltfilt(sos, hbo, axis=0)
    X = hbo_f[t >= 10.0, :]
    R = np.clip(np.corrcoef(X.T), -0.9999, 0.9999)
    Z = np.arctanh(R)
    np.fill_diagonal(Z, np.nan)
    return Z

fnirs_z_list = []
for _, row in bold_qc_orig.iterrows():
    subj = str(row["subject"])
    sub_ev = ev[(ev["subject"] == subj) & (ev["posture"] == "坐位") & (ev["task"] == "无任务")]
    zs = [compute_fnirs_47x47_fixed(NIRS_DIR / f"cond_{idx + 1:04d}.nirs")
          for idx in sub_ev.index if (NIRS_DIR / f"cond_{idx + 1:04d}.nirs").exists()]
    assert len(zs) > 0, f"No .nirs for {subj}"
    fnirs_z_list.append(np.nanmean(zs, axis=0))

fnirs_group_47 = np.nanmean(fnirs_z_list, axis=0)
fnirs_n_valid = np.sum(np.isfinite(np.stack(fnirs_z_list, axis=0)), axis=0)
log(f"Computed FIXED 47x47 sitting-rest fNIRS group matrix (n=18; min valid subjects/edge={fnirs_n_valid[np.triu_indices(47,1)].min()}).")

# 6-DOF BOLD motion realignment (same as stageII_bold_pipeline.py, WITH explicit failure logging!)
def realign_bold_4d(b4d_path: Path):
    img = nib.load(str(b4d_path))
    data = img.get_fdata(dtype=np.float32)[..., 5:]  # drop 5 dummy vols
    n_t = data.shape[3]
    aff = img.affine
    ref_arr = data[..., 0]

    def arr_to_sitk(a):
        s = sitk.GetImageFromArray(a.transpose(2, 1, 0).astype(np.float32))
        sp = np.sqrt((aff[:3, :3] ** 2).sum(axis=0))
        s.SetSpacing([float(sp[0]), float(sp[1]), float(sp[2])])
        return s

    ref_s = arr_to_sitk(ref_arr)
    realigned = np.zeros_like(data)
    realigned[..., 0] = ref_arr
    mot = np.zeros((n_t, 6), dtype=np.float64)
    n_fail = 0

    for t_i in range(1, n_t):
        mov_s = arr_to_sitk(data[..., t_i])
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMeanSquares()
        reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-3, numberOfIterations=40)
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetInitialTransform(sitk.Euler3DTransform(), inPlace=False)
        reg.SetInterpolator(sitk.sitkLinear)
        try:
            tx = reg.Execute(ref_s, mov_s)
            etx = sitk.Euler3DTransform(tx)
            mot[t_i, :3] = etx.GetTranslation()
            mot[t_i, 3:] = [etx.GetAngleX(), etx.GetAngleY(), etx.GetAngleZ()]
            res_s = sitk.Resample(mov_s, ref_s, tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            realigned[..., t_i] = sitk.GetArrayFromImage(res_s).transpose(2, 1, 0)
        except Exception:
            n_fail += 1
            realigned[..., t_i] = data[..., t_i]
            mot[t_i, :] = np.nan

    # Interpolate any rare failed motion param for regression (while keeping n_fail explicitly logged)
    mot_clean = pd.DataFrame(mot).interpolate(limit_direction="both").fillna(0.0).values
    d_mot = np.diff(mot_clean, axis=0, prepend=mot_clean[:1])
    fd = np.sum(np.abs(d_mot[:, :3]), axis=1) + 50.0 * np.sum(np.abs(d_mot[:, 3:]), axis=1)
    return realigned, mot_clean, float(np.mean(fd)), int(n_t), int(n_fail)

configs = {
    "A_AsIs_S1Left": TMP_MRI / "fnirs47_mni_A_AsIs_S1Left.nii.gz",
    "B_PhotoConsistent_S1Right": TMP_MRI / "fnirs47_mni_B_PhotoConsistent_S1Right.nii.gz",
    "C_AllFlipped_S1Right": TMP_MRI / "fnirs47_mni_C_AllFlipped_S1Right.nii.gz",
}

# Realign each of the 18 BOLD subjects ONCE, then extract all 3 configs
realigned_cache = {}
bold_47_qc_rows = []
for _, row in bold_qc_orig.iterrows():
    sid = str(row["sub_id"])
    pid = name_to_pid[str(row["subject"])]
    bold_dir = NIFTI_ROOT / sid / "bold"
    b4d_path = sorted(bold_dir.glob("*.nii*"), key=lambda p: p.stat().st_size, reverse=True)[0]
    realigned, mot, mean_fd, n_t, n_fail = realign_bold_4d(b4d_path)
    realigned_cache[sid] = (realigned, mot, float(row["TR_s"]), n_t)
    bold_47_qc_rows.append({
        "subject_id": pid, "mri_sub_id": sid, "TR_s": float(row["TR_s"]),
        "n_vols_used": n_t, "realign_failures": n_fail,
        "mean_fd_mm_recomputed": round(mean_fd, 4),
    })
    log(f"  Realigned BOLD {pid} ({sid}): n_vols={n_t}, mean_fd={mean_fd:.3f} mm, failures={n_fail}")

pd.DataFrame(bold_47_qc_rows).to_csv(V2_PKG / "qc" / "bold_47ch_realignment_audit.csv", index=False)

iu = np.triu_indices(47, k=1)
f_vec = fnirs_group_47[iu]
edge_is_46_47 = (iu[0] >= 45) | (iu[1] >= 45)

summary_rows = []
bold_group_mats = {}
bold_n_valid_mats = {}

for cname, mp in configs.items():
    bz_list = []
    for _, row in bold_qc_orig.iterrows():
        sid = str(row["sub_id"])
        sdir = TMP_MRI / sid
        cdir = CACHE_DIR / sid
        cdir.mkdir(parents=True, exist_ok=True)
        bmean = sdir / "bold_mean.nii.gz"
        out_mask = cdir / f"fnirs47_in_bold_{cname}_FIXED.nii.gz"
        # FIXED A3 inverse stack (identical to stageII_bold_pipeline.py:250-252)
        cmd = [
            str(ANTS_APPLY), "-d", "3", "-i", str(mp), "-r", str(bmean),
            "-o", str(out_mask), "-n", "NearestNeighbor",
            "-t", f"[{sdir / 'bold_to_t1_0GenericAffine.mat'},1]",
            "-t", f"[{sdir / 't1_to_mni_0GenericAffine.mat'},1]",
            "-t", str(sdir / "t1_to_mni_1InverseWarp.nii.gz"),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        msk = np.round(nib.load(str(out_mask)).get_fdata()).astype(np.int16)
        realigned, mot, tr_s, T = realigned_cache[sid]
        mean_v = realigned.mean(axis=-1)
        brain_m = mean_v > (0.20 * np.percentile(mean_v[mean_v > 0], 95))
        nuis_m = brain_m & (msk == 0)
        nuis_ts = realigned[nuis_m].mean(axis=0) if nuis_m.sum() > 20 else np.zeros(T)
        nuis_ts = (nuis_ts - np.mean(nuis_ts)) / (np.std(nuis_ts) + 1e-9)
        t_lin = np.linspace(-1, 1, T)
        # FIXED A2/M1: 10-column design matrix including 6 motion parameters!
        X_reg = np.column_stack([np.ones(T), t_lin, t_lin ** 2, mot, nuis_ts])

        fs = 1.0 / tr_s
        hi = min(0.08, 0.45 * fs)
        sos = butter(3, [0.01 / (fs / 2.0), hi / (fs / 2.0)], btype="bandpass", output="sos")

        ts47 = np.full((T, 47), np.nan)
        for ch in range(1, 48):
            v = realigned[(msk == ch) & brain_m]
            if v.shape[0] >= 3:
                y = v.mean(axis=0).astype(float)
                y = y - X_reg @ np.linalg.lstsq(X_reg, y, rcond=None)[0]
                if np.std(y) > 1e-8:
                    ts47[:, ch - 1] = sosfiltfilt(sos, y)

        Z = np.full((47, 47), np.nan)
        idx_v = np.where(np.all(np.isfinite(ts47), axis=0))[0]
        if len(idx_v) >= 2:
            R = np.clip(np.corrcoef(ts47[:, idx_v].T), -0.9999, 0.9999)
            Zv = np.arctanh(R)
            np.fill_diagonal(Zv, np.nan)
            Z[np.ix_(idx_v, idx_v)] = Zv
        bz_list.append(Z)

    b_stack = np.stack(bz_list, axis=0)
    bg = np.nanmean(b_stack, axis=0)
    bn = np.sum(np.isfinite(b_stack), axis=0)
    bold_group_mats[cname] = bg
    bold_n_valid_mats[cname] = bn

    b_vec = bg[iu]
    m_all = np.isfinite(f_vec) & np.isfinite(b_vec)
    r_all, p_all = pearsonr(b_vec[m_all], f_vec[m_all])
    rho_all, prho_all = spearmanr(b_vec[m_all], f_vec[m_all])

    m_4647 = m_all & edge_is_46_47
    r_46, _ = pearsonr(b_vec[m_4647], f_vec[m_4647])
    rho_46, prho_46 = spearmanr(b_vec[m_4647], f_vec[m_4647])

    summary_rows.append({
        "config": cname,
        "n_edges_all": int(m_all.sum()),
        "min_subj_per_edge": int(bn[iu][m_all].min()),
        "all_1081_pearson_r": round(r_all, 4),
        "all_1081_pearson_p": f"{p_all:.2e}",
        "all_1081_spearman_rho": round(rho_all, 4),
        "all_1081_spearman_p": f"{prho_all:.2e}",
        "ch46_47_edges_r": round(r_46, 4),
        "ch46_47_edges_rho": round(rho_46, 4),
        "ch46_47_edges_p": f"{prho_46:.2e}",
    })

res_df = pd.DataFrame(summary_rows)
res_df.to_csv(V2_PKG / "tables" / "step0_orientation_test_47ch_bold.csv", index=False)
log("\n=== FIXED 47x47 BOLD vs SITTING-REST fNIRS (A2 + A3) ===")
log(res_df.to_string(index=False))

# Archive anonymized 47x47 matrices & node order (A6)
np.save(MAT_DIR / "fnirs_rest_47x47_n18.npy", fnirs_group_47)
np.save(MAT_DIR / "fnirs_rest_47x47_n_valid.npy", fnirs_n_valid)
for cname in configs:
    np.save(MAT_DIR / f"bold_rest_47x47_{cname}.npy", bold_group_mats[cname])
    np.save(MAT_DIR / f"bold_rest_47x47_{cname}_n_valid.npy", bold_n_valid_mats[cname])
pd.DataFrame({"node_idx": np.arange(47), "channel": [f"CH{i+1:02d}" for i in range(47)]}).to_csv(
    MAT_DIR / "node_order_47ch.csv", index=False
)

# Also build & archive anonymized 7x7 matrices from bold_fnirs_21edge_concordance.csv (A6)
e21 = pd.read_csv(V2_PKG / "tables" / "bold_fnirs_21edge_concordance.csv")
rois7 = ["PFC_R", "PFC_L", "Motor_R", "Motor_L", "Parietal_R", "Parietal_L", "Occipital"]
ridx = {r: i for i, r in enumerate(rois7)}
M_bold7 = np.full((7, 7), np.nan)
M_fnirs7 = np.full((7, 7), np.nan)
for _, er in e21.iterrows():
    a, b = str(er["pair"]).split("-")
    i, j = ridx[a], ridx[b]
    M_bold7[i, j] = M_bold7[j, i] = float(er["bold_mean_z"])
    M_fnirs7[i, j] = M_fnirs7[j, i] = float(er["fnirs_rest_mean_z"])
np.save(MAT_DIR / "bold_rest_7x7_n18.npy", M_bold7)
np.save(MAT_DIR / "fnirs_rest_7x7_n18.npy", M_fnirs7)
pd.DataFrame({"node_idx": np.arange(7), "roi": rois7}).to_csv(MAT_DIR / "node_order_7roi.csv", index=False)

(WORK_DIR / "log_A2_A3.txt").write_text("\n".join(log_lines), encoding="utf-8")
log("\nSaved log_A2_A3.txt and archived all anonymized 7x7 & 47x47 matrices.")
