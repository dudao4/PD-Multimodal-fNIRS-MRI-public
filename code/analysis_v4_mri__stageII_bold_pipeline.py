from study_paths import configured_path
# -*- coding: utf-8 -*-
import os, json, subprocess, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk
from scipy.signal import butter, sosfiltfilt
from scipy.stats import pearsonr, spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MRI_ROOT = Path(configured_path('PD_MRI_ROOT', ''))
DCM2NIIX = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dcm2nii/dcm2niix.exe'))
ANTS_REG = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/ANTs/antsRegistration.exe'))
ANTS_APPLY = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/ANTs/antsApplyTransforms.exe'))
BRODMANN_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.nii.gz'))
BRODMANN_TXT = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.txt'))
ATAG_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/ATAG_basal_ganglia.nii.gz'))
CEREB_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Cerebellum-SUIT.nii.gz'))

V2_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v2'))
V4_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri'))
B_DIR = V4_ROOT / "phase2_bold"
B_DIR.mkdir(parents=True, exist_ok=True)
NIFTI_ROOT = V4_ROOT / "nifti"
TMP_ROOT = Path(configured_path('PD_MRI_TMP', ''))

match_df = pd.read_csv(configured_path('PD_FNIRS_ROOT', '分析数据/近红外_核磁匹配_37人.csv'))
qc_mri = pd.read_csv(V4_ROOT / "mri_qc_audit.csv")
master_v4 = pd.read_csv(V4_ROOT / "master_multimodal_v4.csv")


def build_combined_mni_atlas():
    out_p = TMP_ROOT / "combined_bold_atlas_mni.nii.gz"
    if out_p.exists():
        return out_p
    ba_sitk = sitk.ReadImage(str(BRODMANN_PATH))
    ba_arr = np.round(sitk.GetArrayFromImage(ba_sitk)).astype(np.int16)

    ba_map = {}
    for line in BRODMANN_TXT.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].isdigit():
            ba_map[parts[1]] = int(parts[0])

    def ba_ids(prefixes, hemi):
        return [
            v
            for k, v in ba_map.items()
            if k.endswith(f"_{hemi}") and any(k.startswith(p + "_") for p in prefixes)
        ]

    # Labels 1..7 = 7 fNIRS-matched cortical ROIs; 8..11 = subcortical/cerebellar ROIs
    comb = np.zeros_like(ba_arr, dtype=np.int16)
    comb[np.isin(ba_arr, ba_ids(["BA9", "BA10", "BA11", "BA44", "BA45", "BA46", "BA47"], "R"))] = 1  # PFC_R
    comb[np.isin(ba_arr, ba_ids(["BA9", "BA10", "BA11", "BA44", "BA45", "BA46", "BA47"], "L"))] = 2  # PFC_L
    comb[np.isin(ba_arr, ba_ids(["BA4", "BA6"], "R"))] = 3  # Motor_R
    comb[np.isin(ba_arr, ba_ids(["BA4", "BA6"], "L"))] = 4  # Motor_L
    comb[np.isin(ba_arr, ba_ids(["BA5", "BA7", "BA39", "BA40"], "R"))] = 5  # Parietal_R
    comb[np.isin(ba_arr, ba_ids(["BA5", "BA7", "BA39", "BA40"], "L"))] = 6  # Parietal_L
    comb[np.isin(ba_arr, ba_ids(["BA17", "BA18", "BA19"], "L") + ba_ids(["BA17", "BA18", "BA19"], "R"))] = 7  # Occipital

    # Resample ATAG basal ganglia & SUIT cerebellum onto Brodmann grid
    atag_res = sitk.Resample(sitk.ReadImage(str(ATAG_PATH)), ba_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    atag_arr = np.round(sitk.GetArrayFromImage(atag_res)).astype(np.int16)
    comb[np.isin(atag_arr, [7, 8])] = 8  # Striatum
    comb[np.isin(atag_arr, [9, 10, 11, 12])] = 9  # GP (GPe/GPi)
    comb[np.isin(atag_arr, [3, 4, 5, 6])] = 10  # SN_STN

    if CEREB_PATH.exists():
        cer_res = sitk.Resample(sitk.ReadImage(str(CEREB_PATH)), ba_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        cer_arr = np.round(sitk.GetArrayFromImage(cer_res)).astype(np.int16)
        comb[(cer_arr > 0) & (comb == 0)] = 11  # Cerebellum

    out_img = sitk.GetImageFromArray(comb)
    out_img.CopyInformation(ba_sitk)
    sitk.WriteImage(out_img, str(out_p))
    return out_p


def pick_best_bold_dir(case_dirs):
    cands = []
    for d in case_dirs:
        p = MRI_ROOT / d
        if not p.exists():
            continue
        for dp, dns, fns in os.walk(p):
            if len(fns) < 50:
                continue
            rel = str(Path(dp).relative_to(p))
            low = rel.lower()
            if any(k in low for k in ["bold", "rest", "fmri", "epi"]) and not any(
                k in low for k in ["dti", "diff", "dwi", "t1", "t2"]
            ):
                cands.append((len(fns), Path(dp), f"{d}/{rel}"))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0]


def run_dcm2niix_bold(src_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("BOLD*.nii.gz"), key=lambda p: p.stat().st_size, reverse=True)
    if existing:
        return existing[0]
    subprocess.run(
        [str(DCM2NIIX), "-z", "y", "-b", "y", "-f", "BOLD", "-o", str(out_dir), str(src_dir)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    produced = sorted(out_dir.glob("BOLD*.nii.gz"), key=lambda p: p.stat().st_size, reverse=True)
    return produced[0] if produced else None


def realign_bold_and_fd(data, sp):
    """3D rigid realignment to temporal mean; return (realigned_4d, motion_6col, mean_fd, pct_fd_gt05)."""
    n_t = data.shape[3]
    ref_arr = np.mean(data, axis=3)
    fixed = sitk.GetImageFromArray(ref_arr.transpose(2, 1, 0))
    fixed.SetSpacing(sp)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMeanSquares()
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.20, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=0.5, minStep=1e-3, numberOfIterations=25)
    reg.SetOptimizerScalesFromPhysicalShift()

    out = np.empty_like(data, dtype=np.float32)
    mot = np.zeros((n_t, 6), dtype=np.float64)  # tx, ty, tz (mm), rx, ry, rz (rad)
    center = [sp[0] * data.shape[0] / 2.0, sp[1] * data.shape[1] / 2.0, sp[2] * data.shape[2] / 2.0]

    for t_i in range(n_t):
        mov = sitk.GetImageFromArray(data[..., t_i].transpose(2, 1, 0))
        mov.SetSpacing(sp)
        tx = sitk.Euler3DTransform()
        tx.SetCenter(center)
        reg.SetInitialTransform(tx, inPlace=True)
        try:
            ftx = reg.Execute(fixed, mov)
            res = sitk.Resample(mov, fixed, ftx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            out[..., t_i] = sitk.GetArrayFromImage(res).transpose(2, 1, 0)
            tr = ftx.GetTranslation()
            mot[t_i, :3] = tr
            mot[t_i, 3:] = [ftx.GetAngleX(), ftx.GetAngleY(), ftx.GetAngleZ()]
        except Exception:
            out[..., t_i] = data[..., t_i]

    # Power FD (mm): sum(|d_trans|) + 50mm * sum(|d_rot_rad|)
    dm = np.diff(mot, axis=0)
    fd = np.sum(np.abs(dm[:, :3]), axis=1) + 50.0 * np.sum(np.abs(dm[:, 3:]), axis=1)
    return out, mot, float(np.mean(fd)), float(np.mean(fd > 0.5) * 100.0)


def finite_z(a, b):
    if a.size < 20 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    r = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(r):
        return np.nan
    r = max(min(r, 0.999999), -0.999999)
    return float(np.arctanh(r))


atlas_mni_p = build_combined_mni_atlas()
ROI_NAMES = {
    1: "PFC_R", 2: "PFC_L", 3: "Motor_R", 4: "Motor_L",
    5: "Parietal_R", 6: "Parietal_L", 7: "Occipital",
    8: "Striatum", 9: "GP", 10: "SN_STN", 11: "Cerebellum",
}
CORTICAL_7 = ["PFC_R", "PFC_L", "Motor_R", "Motor_L", "Parietal_R", "Parietal_L", "Occipital"]

qc_rows = []
fc_rows = []
bold_7x7_list = []

for idx, r in match_df.iterrows():
    if int(r["BOLD病例数"]) <= 0:
        continue
    subj = r["患者"]
    sid = f"sub_{idx+1:02d}"
    wdir = TMP_ROOT / sid
    if not (wdir / "t1_to_mni_1InverseWarp.nii.gz").exists():
        continue

    dirs = [d.strip() for d in str(r["MRI病例目录"]).split(";") if d.strip()]
    best = pick_best_bold_dir(dirs)
    if best is None:
        continue
    _, src_p, rel_lbl = best
    nii_p = run_dcm2niix_bold(src_p, NIFTI_ROOT / sid / "bold")
    if not nii_p or not nii_p.exists():
        continue

    img = nib.load(str(nii_p))
    data = img.get_fdata(dtype=np.float32)
    if data.ndim != 4 or data.shape[3] < 40:
        continue

    json_p = Path(str(nii_p).replace(".nii.gz", ".json"))
    tr = float(img.header.get_zooms()[3]) if len(img.header.get_zooms()) >= 4 and img.header.get_zooms()[3] > 0.1 else 2.0
    if json_p.exists():
        meta = json.loads(json_p.read_text(encoding="utf-8", errors="ignore"))
        if "RepetitionTime" in meta and float(meta["RepetitionTime"]) > 0.1:
            tr = float(meta["RepetitionTime"])

    # Discard first 5 dummy volumes
    data = data[..., 5:]
    sp = tuple(float(z) for z in img.header.get_zooms()[:3])
    realigned, mot, mean_fd, pct_fd05 = realign_bold_and_fd(data, sp)
    mean_bold = np.mean(realigned, axis=3)
    mean_bold_p = wdir / "bold_mean.nii.gz"
    nib.save(nib.Nifti1Image(mean_bold, img.affine), str(mean_bold_p))

    # Rigidly register mean_bold -> individual T1
    b_mat = wdir / "bold_to_t1_0GenericAffine.mat"
    if not b_mat.exists():
        subprocess.run(
            [
                str(ANTS_REG), "-d", "3", "--float", "1",
                "-o", f"[{wdir / 'bold_to_t1_'},{wdir / 'bold_in_t1.nii.gz'}]",
                "-n", "Linear",
                "-r", f"[{wdir / 't1.nii.gz'},{mean_bold_p},1]",
                "-t", "Rigid[0.1]",
                "-m", f"MI[{wdir / 't1.nii.gz'},{mean_bold_p},1,32,Regular,0.25]",
                "-c", "[200x100x50,1e-6,10]",
                "-f", "4x2x1",
                "-s", "2x1x0vox",
            ],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )

    # Inverse-warp combined MNI atlas into native BOLD space (NearestNeighbor)
    atlas_nat_p = wdir / "atlas_in_bold.nii.gz"
    subprocess.run(
        [
            str(ANTS_APPLY), "-d", "3",
            "-i", str(atlas_mni_p),
            "-r", str(mean_bold_p),
            "-o", str(atlas_nat_p),
            "-n", "NearestNeighbor",
            "-t", f"[{b_mat},1]",
            "-t", f"[{wdir / 't1_to_mni_0GenericAffine.mat'},1]",
            "-t", str(wdir / "t1_to_mni_1InverseWarp.nii.gz"),
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    atlas_nat = np.round(nib.load(str(atlas_nat_p)).get_fdata()).astype(int)

    # Brain/non-gray nuisance signal (global non-ROI bright/dark tissue proxy + 6 motion + drift)
    n_t = realigned.shape[3]
    brain_mk = mean_bold > np.percentile(mean_bold[mean_bold > 0], 30)
    non_roi_mk = brain_mk & (atlas_nat == 0)
    gs_nuis = np.mean(realigned[non_roi_mk], axis=0) if non_roi_mk.sum() > 50 else np.mean(realigned[brain_mk], axis=0)
    t_ax = np.linspace(-1, 1, n_t)
    X_nuis = np.column_stack([np.ones(n_t), t_ax, t_ax**2, mot, (gs_nuis - np.mean(gs_nuis)) / (np.std(gs_nuis) + 1e-9)])

    fs = 1.0 / tr
    hi_cut = min(0.08, 0.45 * fs)
    sos = butter(3, [0.01 / (fs / 2.0), hi_cut / (fs / 2.0)], btype="bandpass", output="sos")

    roi_ts = {}
    for rid, rname in ROI_NAMES.items():
        mk = (atlas_nat == rid) & brain_mk
        if mk.sum() < 5:
            roi_ts[rname] = np.full(n_t, np.nan)
            continue
        ts = np.mean(realigned[mk], axis=0).astype(np.float64)
        # Regress nuisance + bandpass
        beta, *_ = np.linalg.lstsq(X_nuis, ts, rcond=None)
        res = ts - X_nuis @ beta
        roi_ts[rname] = sosfiltfilt(sos, res)

    # Compute bilateral cortical means for clean subcortical-cortical couplings
    pfc_ts = np.nanmean(np.vstack([roi_ts["PFC_L"], roi_ts["PFC_R"]]), axis=0)
    mot_ts = np.nanmean(np.vstack([roi_ts["Motor_L"], roi_ts["Motor_R"]]), axis=0)
    par_ts = np.nanmean(np.vstack([roi_ts["Parietal_L"], roi_ts["Parietal_R"]]), axis=0)

    fc_rec = {
        "sub_id": sid,
        "subject": subj,
        "TR_s": round(tr, 3),
        "n_vols_used": n_t,
        "mean_fd_mm": round(mean_fd, 4),
        "pct_fd_gt05": round(pct_fd05, 2),
        "BOLD_Striatum_PFC": finite_z(roi_ts["Striatum"], pfc_ts),
        "BOLD_Striatum_Motor": finite_z(roi_ts["Striatum"], mot_ts),
        "BOLD_Striatum_Parietal": finite_z(roi_ts["Striatum"], par_ts),
        "BOLD_GP_Motor": finite_z(roi_ts["GP"], mot_ts),
        "BOLD_SNSTN_Motor": finite_z(roi_ts["SN_STN"], mot_ts),
        "BOLD_SNSTN_PFC": finite_z(roi_ts["SN_STN"], pfc_ts),
        "BOLD_Cereb_Motor": finite_z(roi_ts["Cerebellum"], mot_ts),
        "BOLD_Cereb_PFC": finite_z(roi_ts["Cerebellum"], pfc_ts),
        "BOLD_PFC_Motor": finite_z(pfc_ts, mot_ts),
    }
    fc_rows.append(fc_rec)
    qc_rows.append(
        {
            "sub_id": sid,
            "subject": subj,
            "shape": "x".join(map(str, img.shape)),
            "TR_s": round(tr, 3),
            "n_vols_used": n_t,
            "mean_fd_mm": round(mean_fd, 4),
            "pct_fd_gt05": round(pct_fd05, 2),
            "src": rel_lbl,
        }
    )

    # 7x7 cortical FC matrix
    mat7 = np.full((7, 7), np.nan)
    for a_i, ra in enumerate(CORTICAL_7):
        for b_i, rb in enumerate(CORTICAL_7):
            if a_i != b_i:
                mat7[a_i, b_i] = finite_z(roi_ts[ra], roi_ts[rb])
    bold_7x7_list.append(mat7)
    print(f"BOLD {sid} {subj}: vols={n_t}, TR={tr:.2f}s, meanFD={mean_fd:.3f}mm | Str-Mot={fc_rec['BOLD_Striatum_Motor']:.3f}, Cer-Mot={fc_rec['BOLD_Cereb_Motor']:.3f}", flush=True)

qc_df = pd.DataFrame(qc_rows)
fc_df = pd.DataFrame(fc_rows)
qc_df.to_csv(B_DIR / "bold_qc_audit.csv", index=False, encoding="utf-8-sig")
fc_df.to_csv(B_DIR / "bold_subcortical_fc_18.csv", index=False, encoding="utf-8-sig")

# 1. Subcortical-Cortical BOLD FC vs Mobile fNIRS / Gait / UPDRS
merged = fc_df.merge(master_v4.drop(columns=["sub_id"]), on="subject", how="left")
bold_cols = [
    "BOLD_Striatum_PFC", "BOLD_Striatum_Motor", "BOLD_Striatum_Parietal",
    "BOLD_GP_Motor", "BOLD_SNSTN_Motor", "BOLD_SNSTN_PFC",
    "BOLD_Cereb_Motor", "BOLD_Cereb_PFC", "BOLD_PFC_Motor",
]
endpoints = [
    "tddr_cbsi_PFC_threeway", "tddr_cbsi_Motor_threeway",
    "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", "WholeNet_coh_ON_minus_OFF",
    "median_cycle_s_ON_minus_OFF_pct", "updrs_imp_pct",
]
st_rows = []
for bc in bold_cols:
    for ep in endpoints:
        sub = merged[[bc, ep]].dropna()
        if len(sub) < 10:
            continue
        rp, pp = pearsonr(sub[bc], sub[ep])
        rs, ps = spearmanr(sub[bc], sub[ep])
        st_rows.append(
            {
                "bold_metric": bc, "endpoint": ep, "n": len(sub),
                "pearson_r": round(float(rp), 4), "pearson_p": round(float(pp), 5),
                "spearman_rho": round(float(rs), 4), "spearman_p": round(float(ps), 5),
            }
        )
st_df = pd.DataFrame(st_rows).sort_values("spearman_p")
st_df.to_csv(B_DIR / "stats_bold_multimodal.csv", index=False, encoding="utf-8-sig")

# 2. Cross-modal 7x7 cortical FC concordance: BOLD vs Sitting Resting-State fNIRS (same 18 subjects)
fnirs_pair = pd.read_csv(V2_ROOT / "connectivity_clinical" / "connectivity_7roi_21pairs.csv")
fnirs_rest = fnirs_pair[
    (fnirs_pair["subject"].isin(fc_df["subject"]))
    & (fnirs_pair["posture"] == "坐位")
    & (fnirs_pair["task"] == "无任务")
]
fnirs_7x7 = np.full((7, 7), np.nan)
idx7 = {r: k for k, r in enumerate(CORTICAL_7)}
for (ra, rb), grp in fnirs_rest.groupby(["roi_a", "roi_b"]):
    if ra in idx7 and rb in idx7:
        ia, ib = idx7[ra], idx7[rb]
        fnirs_7x7[ia, ib] = fnirs_7x7[ib, ia] = grp["fisher_z"].mean()

bold_7x7_mean = np.nanmean(np.stack(bold_7x7_list, axis=0), axis=0)
tri = np.triu_indices(7, k=1)
v_bold = bold_7x7_mean[tri]
v_fnirs = fnirs_7x7[tri]
r_conc, p_conc = pearsonr(v_bold, v_fnirs)
rho_conc, prho_conc = spearmanr(v_bold, v_fnirs)

# Fig: 1x3 (BOLD 7x7, fNIRS 7x7, Cross-modal concordance + top subcortical link)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
im0 = axes[0].imshow(bold_7x7_mean, cmap="YlOrRd", vmin=0, vmax=1.0)
axes[0].set_title(f"rs-fMRI BOLD 7-ROI FC (n={len(fc_df)})", fontsize=10, fontweight="bold")
im1 = axes[1].imshow(fnirs_7x7, cmap="YlOrRd", vmin=0, vmax=1.5)
axes[1].set_title(f"Sitting Rest fNIRS 7-ROI FC (Same n={len(fc_df)})", fontsize=10, fontweight="bold")
for ax, mat in [(axes[0], bold_7x7_mean), (axes[1], fnirs_7x7)]:
    ax.set_xticks(range(7)); ax.set_yticks(range(7))
    ax.set_xticklabels(CORTICAL_7, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(CORTICAL_7, fontsize=8)
    for r_i in range(7):
        for c_i in range(7):
            if r_i != c_i and np.isfinite(mat[r_i, c_i]):
                ax.text(c_i, r_i, f"{mat[r_i, c_i]:.2f}", ha="center", va="center", fontsize=7.5)
fig.colorbar(im0, ax=axes[0], shrink=0.78)
fig.colorbar(im1, ax=axes[1], shrink=0.78)

axes[2].scatter(v_bold, v_fnirs, s=60, color="#2b6cb0", edgecolors="k", lw=0.6)
coef = np.polyfit(v_bold, v_fnirs, 1)
xs = np.linspace(v_bold.min(), v_bold.max(), 40)
axes[2].plot(xs, np.polyval(coef, xs), "r--", lw=1.3)
axes[2].set_xlabel("rs-fMRI BOLD Edge FC (Fisher z)")
axes[2].set_ylabel("Sitting Rest fNIRS Edge FC (Fisher z)")
axes[2].set_title(f"21-Edge Spatial Concordance\nr={r_conc:.3f} (p={p_conc:.4f}) | ρ={rho_conc:.3f} (p={prho_conc:.4f})", fontsize=9.5, fontweight="bold")
fig.suptitle("Phase II: Cross-Modal Resting-State Cortical FC Concordance (rs-fMRI BOLD vs fNIRS, n=18)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(B_DIR / "fig_v4_bold_fnirs_concordance.png", dpi=180)
plt.close(fig)

print(f"\n=== PHASE II BOLD SUMMARY (n={len(fc_df)}) ===")
print(f"Mean FD: {qc_df['mean_fd_mm'].mean():.3f} ± {qc_df['mean_fd_mm'].std(ddof=1):.3f} mm (max {qc_df['mean_fd_mm'].max():.3f} mm)")
print(f"21-Edge Spatial Concordance (BOLD vs Sitting Rest fNIRS): r={r_conc:.4f} (p={p_conc:.5f}), rho={rho_conc:.4f} (p={prho_conc:.5f})")
print("\n=== TOP SUBCORTICAL-CORTICAL BOLD vs fNIRS/GAIT/UPDRS CORRELATIONS ===")
print(st_df.head(10).to_string(index=False))
