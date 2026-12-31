"""
Phase IV-Cortical Step 2:
34-Subject Individualized T1w MRI Cortical Projection:
  1. True outermost scalp surface extraction (exterior-air connected component touching volume corners)
  2. Channel-specific Scalp-to-Cortex Distance (SCD, mm) in native T1w space (34 x 47)
  3. SCD-adjusted partial correlation sensitivity tests with exact df = n - 2 - k
"""
from study_paths import configured_path
import subprocess, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import binary_closing, binary_dilation, label
from scipy.spatial import cKDTree
from scipy import stats
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")

OUT_DIR = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri/phase4_cortical_source'))
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_ROOT = Path(configured_path('PD_MRI_TMP', ''))
ANTS_APPLY = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/ANTs/antsApplyTransforms.exe'))
MASK_MNI = TMP_ROOT / "fnirs47_mni_B_PhotoConsistent_S1Right.nii.gz"
assert MASK_MNI.exists(), "Run Step 0 first!"

mri_df = pd.read_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/mri_dti_t1_features.csv'))
master = pd.read_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/master_subject_v3.csv'))
updrs = pd.read_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/updrs_complete_37_paired.csv'))
roi_v2 = pd.read_csv(configured_path('PD_WORK_ROOT', 'release_package/tables/roi_channels_v2.csv'))

# 1. Compute individualized Scalp-to-Cortex Distance (SCD) for all 34 T1w subjects
scd_rows = []
for _, row in mri_df.iterrows():
    sub_id = row["sub_id"]
    subj = row["subject"]
    sdir = TMP_ROOT / sub_id
    t1_p = sdir / "t1.nii.gz"
    out_m = sdir / "fnirs47_in_t1_B.nii.gz"
    if not out_m.exists():
        cmd = [
            str(ANTS_APPLY), "-d", "3", "-i", str(MASK_MNI), "-r", str(t1_p),
            "-o", str(out_m), "-n", "NearestNeighbor",
            "-t", str(sdir / "t1_to_mni_1InverseWarp.nii.gz"),
            "-t", f"[{sdir / 't1_to_mni_0GenericAffine.mat'},1]",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    t1_img = nib.load(str(t1_p))
    t1_data = t1_img.get_fdata(dtype=np.float32)
    aff = t1_img.affine
    msk = np.round(nib.load(str(out_m)).get_fdata()).astype(np.int16)

    # Downsample T1 by factor 2 for fast, clean OUTERMOST scalp surface extraction (~2mm precision)
    t1_ds = t1_data[::2, ::2, ::2]
    pos = t1_ds[t1_ds > 0]
    thr = 0.12 * np.percentile(pos, 95)
    head_raw = t1_ds > thr
    # Seal small scalp/ear/neck gaps with 3D closing (4 iterations ~ 8mm)
    head_closed = binary_closing(head_raw, iterations=4)
    # Identify ONLY exterior background air connected to the 8 volume corners (excludes internal CSF/skull!)
    air = ~head_closed
    lbl, _ = label(air)
    corner_labels = set()
    for ci in (0, -1):
        for cj in (0, -1):
            for ck in (0, -1):
                lv = int(lbl[ci, cj, ck])
                if lv > 0:
                    corner_labels.add(lv)
    ext_air = np.isin(lbl, list(corner_labels))
    # True solid head = everything NOT in exterior air; outermost scalp shell = boundary touching ext_air
    solid_head = ~ext_air
    shell = solid_head & binary_dilation(ext_air, iterations=1)
    # Exclude artificial inferior neck cut plane (k == 0)
    shell[:, :, 0] = False
    shell_ijk = np.argwhere(shell) * 2  # map back to full-res voxel indices
    shell_xyz = nib.affines.apply_affine(aff, shell_ijk)
    tree = cKDTree(shell_xyz)

    rec = {"sub_id": sub_id, "subject": subj}
    ch_scds = []
    for ch in range(1, 48):
        vox = np.argwhere(msk == ch)
        if len(vox) < 5:
            rec[f"SCD_ch{ch:02d}"] = np.nan
            continue
        xyz = nib.affines.apply_affine(aff, vox)
        # Crown of cortical ROI = closest 10% of cortical voxels to the scalp surface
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
scd_df.to_csv(OUT_DIR / "step2_individualized_scd_34x47.csv", index=False, encoding="utf-8-sig")

print("=== STEP 2: INDIVIDUALIZED SCALP-TO-CORTEX DISTANCE (SCD, n=34) ===")
for col in ["SCD_Global_mm", "SCD_PFC_mm", "SCD_Motor_mm", "SCD_Parietal_mm", "SCD_Occipital_mm"]:
    s = scd_df[col]
    print(f"  {col:18s}: mean = {s.mean():.2f} +/- {s.std():.2f} mm (range {s.min():.1f} - {s.max():.1f} mm)")

# 2. Test whether individualized SCD confounds key fNIRS brain-behavior / clinical relationships
df = master.merge(updrs[["subject", "updrs_off", "updrs_on", "updrs_imp_pct"]], on="subject", how="left")
df = df.merge(scd_df[["subject", "SCD_Global_mm", "SCD_PFC_mm", "SCD_Motor_mm", "SCD_Parietal_mm"]], on="subject", how="left")
df = df.merge(mri_df[["subject", "T1_log_affine_scale", "GM_FPM_Composite_logJ_nl"]], on="subject", how="left")

# Check direct correlation between SCD and primary fNIRS endpoints
print("\n=== DIRECT CORRELATION: INDIVIDUALIZED SCD vs fNIRS ENDPOINTS (n=34) ===")
scd_tests = [
    ("SCD_PFC_mm", "tddr_cbsi_PFC_threeway"),
    ("SCD_Motor_mm", "tddr_cbsi_Motor_threeway"),
    ("SCD_Parietal_mm", "tddr_cbsi_Parietal_threeway"),
    ("SCD_Parietal_mm", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF"),
    ("SCD_Global_mm", "WholeNet_coh_ON_minus_OFF"),
]
for sc, fc in scd_tests:
    sub = df[[sc, fc]].dropna()
    r, pr = pearsonr(sub[sc], sub[fc])
    rho, prho = spearmanr(sub[sc], sub[fc])
    print(f"  {sc:16s} vs {fc:44s}: n={len(sub)}, r={r:+.3f} (p={pr:.4f}), rho={rho:+.3f} (p={prho:.4f})")

# Partial correlations controlling for individualized SCD with exact df = n - 2 - k!
def partial_stats(data, x, y, covs):
    sub = data[[x, y] + covs].dropna()
    n = len(sub)
    df_dof = n - 2 - len(covs)
    X = np.column_stack([np.ones(n)] + [sub[c].values for c in covs])
    rx = sub[x].values - X @ np.linalg.lstsq(X, sub[x].values, rcond=None)[0]
    ry = sub[y].values - X @ np.linalg.lstsq(X, sub[y].values, rcond=None)[0]
    r = float(np.corrcoef(rx, ry)[0, 1])
    t_r = r * np.sqrt(df_dof / max(1e-12, 1.0 - r ** 2))
    pr = float(2.0 * stats.t.sf(abs(t_r), df_dof))
    Xr = np.column_stack([np.ones(n)] + [pd.Series(sub[c].values).rank().values for c in covs])
    rxr = pd.Series(sub[x].values).rank().values - Xr @ np.linalg.lstsq(Xr, pd.Series(sub[x].values).rank().values, rcond=None)[0]
    ryr = pd.Series(sub[y].values).rank().values - Xr @ np.linalg.lstsq(Xr, pd.Series(sub[y].values).rank().values, rcond=None)[0]
    rho = float(np.corrcoef(rxr, ryr)[0, 1])
    t_rho = rho * np.sqrt(df_dof / max(1e-12, 1.0 - rho ** 2))
    prho = float(2.0 * stats.t.sf(abs(t_rho), df_dof))
    return n, r, pr, rho, prho

p_rows = []
print("\n=== SCD-ADJUSTED PARTIAL CORRELATIONS (Ruling Out Optical Path-Length Attenuation) ===")
for lbl, x, y, covs in [
    ("UPDRS_imp% vs Parietal Turn-Walk (ctrl SCD_Parietal)", "updrs_imp_pct", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", ["SCD_Parietal_mm"]),
    ("UPDRS_imp% vs Parietal Turn-Walk (ctrl SCD_Parietal+Atrophy+ICV)", "updrs_imp_pct", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", ["SCD_Parietal_mm", "GM_FPM_Composite_logJ_nl", "T1_log_affine_scale"]),
    ("Walk Speedup% vs PFC 3-way (ctrl SCD_PFC)", "median_walk_lap_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", ["SCD_PFC_mm"]),
    ("Cycle Speedup% vs PFC 3-way (ctrl SCD_PFC+Atrophy+ICV)", "median_cycle_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway", ["SCD_PFC_mm", "GM_FPM_Composite_logJ_nl", "T1_log_affine_scale"]),
    ("UPDRS_imp% vs WholeNet_coh ON-OFF (ctrl SCD_Global)", "updrs_imp_pct", "WholeNet_coh_ON_minus_OFF", ["SCD_Global_mm"]),
]:
    n, r, pr, rho, prho = partial_stats(df, x, y, covs)
    p_rows.append({"pair": lbl, "n": n, "partial_r": round(r, 4), "p_r": round(pr, 5), "partial_rho": round(rho, 4), "p_rho": round(prho, 5)})
    print(f"  {lbl:64s}: n={n}, r={r:+.3f} (p={pr:.4f}), rho={rho:+.3f} (p={prho:.4f})")

pd.DataFrame(p_rows).to_csv(OUT_DIR / "step2_scd_adjusted_partial_stats.csv", index=False)
