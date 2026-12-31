"""
Phase IV-Cortical Step 0 & Step 3:
  Step 0: Empirical 3T rs-fMRI BOLD Left/Right Orientation Verification (S1 Left vs Right, CH46/47)
  Step 3: 47-Channel (1,081-Edge) Individualized Cortical BOLD vs Sitting-Rest fNIRS Concordance (n=18)
"""
from study_paths import configured_path
import os, glob, subprocess, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from scipy.stats import pearsonr, spearmanr
from mne.preprocessing.nirs._tddr import _TDDR

warnings.filterwarnings("ignore")

OUT_DIR = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri/phase4_cortical_source'))
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_ROOT = Path(configured_path('PD_MRI_TMP', ''))
NIFTI_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri/nifti'))
ANTS_APPLY = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/ANTs/antsApplyTransforms.exe'))
MNI_T1 = Path(configured_path('PD_LEADDBS_ROOT', 'templates/space/MNI152NLin2009bAsym/t1.nii'))
BRODMANN_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.nii.gz'))
NIRS_DIR = Path(configured_path('PD_WORK_ROOT', 'analysis/homer3_inputs'))
MNI_CSV = Path(__file__).resolve().parent.parent / "tables" / "source_optode_mni_coords_47ch.csv"

# 1. Load 47-channel MNI coordinates
mni_raw = pd.read_csv(MNI_CSV, header=None, names=["label", "x", "y", "z"])
mni_ch = mni_raw[mni_raw["label"].str.strip().str.startswith("CH")].copy()
mni_ch["ch"] = mni_ch["label"].str.extract(r"CH(\d+)").astype(int)
mni_ch = mni_ch.sort_values("ch").reset_index(drop=True)
assert len(mni_ch) == 47

# Build 3 candidate coordinate tables
coords_A = mni_ch[["ch", "x", "y", "z"]].copy()  # As-is: S1=-52 (L), CH46=-13 (L), CH47=+16 (R)
coords_B = coords_A.copy()
coords_B.loc[coords_B["ch"] <= 45, "x"] = -coords_B.loc[coords_B["ch"] <= 45, "x"]  # S1=+52 (R), CH46=-13 (L), CH47=+16 (R)
coords_C = coords_A.copy()
coords_C["x"] = -coords_C["x"]  # Pure mirror: S1=+52 (R), CH46=+13 (R), CH47=-16 (L)

configs = {"A_AsIs_S1Left": coords_A, "B_PhotoConsistent_S1Right": coords_B, "C_AllFlipped_S1Right": coords_C}

# 2. Build 47-channel cortical ROI masks in MNI space (radius = 12 mm constrained to cortical Brodmann GM)
ba_img = nib.load(str(BRODMANN_PATH))
ba_data = ba_img.get_fdata()
gm_mask = ba_data > 0
aff = ba_img.affine
grid_shape = ba_data.shape
# Precompute physical RAS coordinates of all GM voxels
gm_ijk = np.argwhere(gm_mask)
gm_xyz = nib.affines.apply_affine(aff, gm_ijk)

mask_paths = {}
for cname, cdf in configs.items():
    mp = TMP_ROOT / f"fnirs47_mni_{cname}.nii.gz"
    if not mp.exists():
        # Assign each GM voxel within 14 mm to its nearest channel center (Voronoi within 14mm -> zero overlap, guaranteed coverage!)
        ch_xyz = cdf[["x", "y", "z"]].values  # (47, 3)
        # First project each scalp MNI coordinate slightly inward onto nearest cortical GM voxel
        proj_xyz = np.zeros_like(ch_xyz)
        for j in range(47):
            d2 = np.sum((gm_xyz - ch_xyz[j]) ** 2, axis=1)
            proj_xyz[j] = gm_xyz[np.argmin(d2)]
        # Build non-overlapping 12mm Voronoi spheres around projected cortical centers
        out_arr = np.zeros(grid_shape, dtype=np.int16)
        dists = np.sqrt(((gm_xyz[:, None, :] - proj_xyz[None, :, :]) ** 2).sum(axis=2))  # (N_gm, 47)
        min_idx = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(gm_xyz)), min_idx]
        keep = min_d <= 12.0
        ijk_k = gm_ijk[keep]
        out_arr[ijk_k[:, 0], ijk_k[:, 1], ijk_k[:, 2]] = (min_idx[keep] + 1).astype(np.int16)
        nib.save(nib.Nifti1Image(out_arr, aff), str(mp))
    mask_paths[cname] = mp

print("Built 3 MNI 47-ch cortical projection masks.")

# 3. Compute 47x47 sitting-rest fNIRS HbO Fisher-z FC for the 18 BOLD subjects
bold_qc = pd.read_csv(configured_path('PD_WORK_ROOT', 'analysis_v4_mri/phase2_bold/bold_qc_audit.csv'))
ev = pd.read_csv(configured_path('PD_WORK_ROOT', 'analysis/events_conditions.csv'))

abs_coef = np.array([[89.817, 253.83666], [243.6574, 159.210996]], float)
iEL = np.linalg.pinv(abs_coef * 0.03 * 6.0)

def compute_fnirs_47x47(nirs_path):
    m = loadmat(str(nirs_path))
    d = np.asarray(m["d"], dtype=float)  # (T, 94)
    t = np.asarray(m["t"], dtype=float).ravel()
    fs = 1.0 / np.median(np.diff(t))
    d = np.clip(d, 1e-6, None)
    od = -np.log(d / np.mean(d, axis=0, keepdims=True))
    # TDDR per channel
    od_c = _TDDR(od.T.copy(), fs).T
    # MBLL -> HbO (T, 47)
    od730 = od_c[:, :47]
    od850 = od_c[:, 47:94]
    hbo = iEL[0, 0] * od730 + iEL[0, 1] * od850
    sos = butter(3, [0.01 / (fs / 2.0), 0.10 / (fs / 2.0)], btype="bandpass", output="sos")
    hbo_f = sosfiltfilt(sos, hbo, axis=0)
    # Use 10..end stable resting segment
    sl = t >= 10.0
    X = hbo_f[sl, :]
    R = np.corrcoef(X.T)
    R = np.clip(R, -0.9999, 0.9999)
    Z = np.arctanh(R)
    np.fill_diagonal(Z, np.nan)
    return Z

fnirs_z_list = []
for _, row in bold_qc.iterrows():
    subj = row["subject"]
    sub_ev = ev[(ev["subject"] == subj) & (ev["posture"] == "坐位") & (ev["task"] == "无任务")]
    zs = []
    for idx in sub_ev.index:
        p = NIRS_DIR / f"cond_{idx + 1:04d}.nirs"
        if p.exists():
            zs.append(compute_fnirs_47x47(p))
    assert len(zs) > 0, f"No .nirs found for {subj}"
    fnirs_z_list.append(np.nanmean(zs, axis=0))

fnirs_group_47 = np.nanmean(fnirs_z_list, axis=0)  # (47, 47)
print("Computed 47x47 sitting-rest fNIRS group FC matrix (n=18).")

# 4. Extract 47-channel BOLD FC for all 3 configs across the 18 subjects
def extract_bold_47x47(sub_id, tr_s, mask_mni_path, cname):
    sdir = TMP_ROOT / sub_id
    bold_dir = NIFTI_ROOT / sub_id / "bold"
    b4d_cands = sorted(bold_dir.glob("*.nii*"), key=lambda p: p.stat().st_size, reverse=True)
    b4d_path = b4d_cands[0]
    bmean = sdir / "bold_mean.nii.gz"
    out_mask = sdir / f"fnirs47_in_bold_{cname}.nii.gz"
    if not out_mask.exists():
        cmd = [
            str(ANTS_APPLY), "-d", "3", "-i", str(mask_mni_path), "-r", str(bmean),
            "-o", str(out_mask), "-n", "NearestNeighbor",
            "-t", f"[{sdir / 'bold_to_t1_0GenericAffine.mat'},1]",
            "-t", str(sdir / "t1_to_mni_1InverseWarp.nii.gz"),
            "-t", f"[{sdir / 't1_to_mni_0GenericAffine.mat'},1]",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    msk = np.round(nib.load(str(out_mask)).get_fdata()).astype(np.int16)
    b4d = nib.load(str(b4d_path)).get_fdata(dtype=np.float32)
    # Discard first 5 dummy vols
    b4d = b4d[..., 5:]
    T = b4d.shape[-1]
    # Brain mask (mean > 20% of 95th percentile) & non-ROI nuisance mean
    mean_v = b4d.mean(axis=-1)
    brain_m = mean_v > (0.20 * np.percentile(mean_v[mean_v > 0], 95))
    nuis_m = brain_m & (msk == 0)
    nuis_ts = b4d[nuis_m].mean(axis=0) if nuis_m.sum() > 20 else np.zeros(T)
    t_lin = np.linspace(-1, 1, T)
    X_reg = np.column_stack([np.ones(T), t_lin, t_lin ** 2, nuis_ts])

    fs = 1.0 / float(tr_s)
    hi = min(0.08, 0.45 * fs)
    sos = butter(3, [0.01 / (fs / 2.0), hi / (fs / 2.0)], btype="bandpass", output="sos")

    ts47 = np.full((T, 47), np.nan)
    for ch in range(1, 48):
        v = b4d[msk == ch]
        if v.shape[0] >= 3:
            y = v.mean(axis=0).astype(float)
            y = y - X_reg @ np.linalg.lstsq(X_reg, y, rcond=None)[0]
            if np.std(y) > 1e-8:
                ts47[:, ch - 1] = sosfiltfilt(sos, y)

    Z = np.full((47, 47), np.nan)
    valid = np.all(np.isfinite(ts47), axis=0)
    idx_v = np.where(valid)[0]
    if len(idx_v) >= 2:
        R = np.corrcoef(ts47[:, idx_v].T)
        R = np.clip(R, -0.9999, 0.9999)
        Zv = np.arctanh(R)
        np.fill_diagonal(Zv, np.nan)
        Z[np.ix_(idx_v, idx_v)] = Zv
    return Z

iu = np.triu_indices(47, k=1)
f_vec = fnirs_group_47[iu]

# Specifically identify edges touching CH46 or CH47 (the critical tie-breaker between Config A, B, C!)
edge_is_46_47 = (iu[0] >= 45) | (iu[1] >= 45)
# Also edges between CH46/47 and Left vs Right hemisphere channels
# Specifically: CH46 is S23 (screen-right = 左 in photo), CH47 is S24 (screen-left = 右 in photo)
# If Config B is true (S1=R, CH46=L, CH47=R), then CH47 should correlate MORE with S1-side channels than CH46 does!
summary_rows = []
bold_group_mats = {}
for cname, mp in mask_paths.items():
    bz_list = []
    for _, row in bold_qc.iterrows():
        bz_list.append(extract_bold_47x47(row["sub_id"], row["TR_s"], mp, cname))
    bg = np.nanmean(bz_list, axis=0)
    bold_group_mats[cname] = bg
    b_vec = bg[iu]
    m_all = np.isfinite(f_vec) & np.isfinite(b_vec)
    r_all, p_all = pearsonr(b_vec[m_all], f_vec[m_all])
    rho_all, prho_all = spearmanr(b_vec[m_all], f_vec[m_all])

    m_4647 = m_all & edge_is_46_47
    r_46, p_46 = pearsonr(b_vec[m_4647], f_vec[m_4647])
    rho_46, prho_46 = spearmanr(b_vec[m_4647], f_vec[m_4647])

    summary_rows.append({
        "config": cname,
        "n_edges_all": int(m_all.sum()),
        "all_1081_pearson_r": round(r_all, 4),
        "all_1081_pearson_p": f"{p_all:.2e}",
        "all_1081_spearman_rho": round(rho_all, 4),
        "all_1081_spearman_p": f"{prho_all:.2e}",
        "ch46_47_edges_r": round(r_46, 4),
        "ch46_47_edges_rho": round(rho_46, 4),
        "ch46_47_edges_p": f"{prho_46:.2e}",
    })

res_df = pd.DataFrame(summary_rows)
res_df.to_csv(OUT_DIR / "step0_orientation_test_47ch_bold.csv", index=False)
np.save(OUT_DIR / "fnirs_rest_47x47_n18.npy", fnirs_group_47)
for cname, bg in bold_group_mats.items():
    np.save(OUT_DIR / f"bold_rest_47x47_{cname}.npy", bg)

print("\n=== STEP 0 & STEP 3: 47x47 (1,081-EDGE) BOLD vs SITTING-REST fNIRS ORIENTATION TEST ===")
print(res_df.to_string(index=False))

# Direct diagnostic on fNIRS itself: does CH46 correlate more with S1-side (x_mid<20) or S19-side (x_mid>20)?
v2 = pd.read_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/roi_channels_v2.csv'))
s1_side = v2[(v2["通道"] <= 45) & (v2["x_mid"] < 20)]["通道"].values - 1
s19_side = v2[(v2["通道"] <= 45) & (v2["x_mid"] > 20)]["通道"].values - 1
print("\n=== DIRECT EMPIRICAL CHECK ON CH46 (idx 45) & CH47 (idx 46) ===")
print(f"fNIRS CH46 mean FC with S1-side: {np.nanmean(fnirs_group_47[45, s1_side]):.3f} | with S19-side: {np.nanmean(fnirs_group_47[45, s19_side]):.3f}")
print(f"fNIRS CH47 mean FC with S1-side: {np.nanmean(fnirs_group_47[46, s1_side]):.3f} | with S19-side: {np.nanmean(fnirs_group_47[46, s19_side]):.3f}")
for cname, bg in bold_group_mats.items():
    print(f"BOLD ({cname}) CH46 with S1-side: {np.nanmean(bg[45, s1_side]):.3f} | S19-side: {np.nanmean(bg[45, s19_side]):.3f} || CH47 with S1-side: {np.nanmean(bg[46, s1_side]):.3f} | S19-side: {np.nanmean(bg[46, s19_side]):.3f}")
