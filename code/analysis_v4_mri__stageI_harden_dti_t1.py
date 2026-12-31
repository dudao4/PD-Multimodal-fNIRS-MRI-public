from study_paths import configured_path
# -*- coding: utf-8 -*-
import subprocess, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")

ANTS_APPLY = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/ANTs/antsApplyTransforms.exe'))
HCP842_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/HCP842_tractography.nii.gz'))
BRODMANN_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.nii.gz'))
BRODMANN_TXT = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.txt'))
ATAG_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/ATAG_basal_ganglia.nii.gz'))

V4_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri'))
P1_DIR = V4_ROOT / "phase1_qc_hardening"
P1_DIR.mkdir(parents=True, exist_ok=True)
TMP_ROOT = Path(configured_path('PD_MRI_TMP', ''))

qc_mri = pd.read_csv(V4_ROOT / "mri_qc_audit.csv")
feats_orig = pd.read_csv(V4_ROOT / "mri_dti_t1_features.csv")
master_v4 = pd.read_csv(V4_ROOT / "master_multimodal_v4.csv")


def load_masks():
    ba_map = {}
    for line in BRODMANN_TXT.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].isdigit():
            ba_map[parts[1]] = int(parts[0])
    ba_img = nib.load(str(BRODMANN_PATH))
    ba_dat = np.round(ba_img.get_fdata()).astype(int)

    def ba_mask(prefixes):
        ids = [v for k, v in ba_map.items() if any(k.startswith(p + "_") or k == p for p in prefixes)]
        return np.isin(ba_dat, ids)

    t1_masks = {
        "VBM_PFC": ba_mask(["BA9", "BA10", "BA11", "BA44", "BA45", "BA46", "BA47"]),
        "VBM_Motor": ba_mask(["BA4", "BA6"]),
        "VBM_Parietal": ba_mask(["BA5", "BA7", "BA39", "BA40"]),
    }
    ba_sitk = sitk.ReadImage(str(BRODMANN_PATH))
    atag_sitk = sitk.ReadImage(str(ATAG_PATH))
    atag_res = sitk.Resample(atag_sitk, ba_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    atag_arr = np.round(sitk.GetArrayFromImage(atag_res)).transpose(2, 1, 0).astype(int)
    t1_masks["VBM_Striatum_BG"] = np.isin(atag_arr, [7, 8, 9, 10, 11, 12])

    hcp_dat = nib.load(str(HCP842_PATH)).get_fdata(dtype=np.float32)
    tract_defs = {
        "SLF_L": [34], "SLF_R": [35], "Corpus_Callosum": [43],
        "CST_L": [4], "CST_R": [5],
        "CorticoStriatal_L": [2], "CorticoStriatal_R": [3],
        "Corticothalamic_L": [6], "Corticothalamic_R": [7],
    }
    hcp_masks = {k: (hcp_dat[..., idxs[0]] > 0.1) for k, idxs in tract_defs.items()}
    return ba_sitk, t1_masks, hcp_masks


def gmm_3class_gm_prob(vals):
    """Fast 1D 3-class EM GMM (CSF < GM < WM) returning posterior probability of GM (middle class)."""
    x = vals.astype(np.float64)
    q = np.percentile(x, [15, 50, 85])
    mu = np.array(q, dtype=np.float64)
    sd = np.full(3, max(np.std(x) * 0.25, 1e-3), dtype=np.float64)
    pi = np.array([0.2, 0.45, 0.35], dtype=np.float64)
    for _ in range(15):
        # E-step
        pdfs = np.vstack([pi[k] * np.exp(-0.5 * ((x - mu[k]) / sd[k]) ** 2) / (sd[k] + 1e-9) for k in range(3)])
        denom = np.sum(pdfs, axis=0, keepdims=True) + 1e-12
        resp = pdfs / denom
        # M-step
        nk = np.sum(resp, axis=1) + 1e-9
        pi = nk / len(x)
        mu = np.sum(resp * x[None, :], axis=1) / nk
        sd = np.sqrt(np.sum(resp * (x[None, :] - mu[:, None]) ** 2, axis=1) / nk + 1e-4)
    order = np.argsort(mu)  # [CSF, GM, WM]
    return resp[order[1]].astype(np.float32)


def motion_correct_dti_and_fit(dti_nii, bval_p, bvec_p, out_dir):
    img = nib.load(str(dti_nii))
    data = img.get_fdata(dtype=np.float32)
    bvals = np.fromstring(Path(bval_p).read_text().strip(), sep=" ")
    bvecs = np.loadtxt(str(bvec_p))
    if bvecs.shape[0] == 3 and bvecs.shape[1] == len(bvals):
        bvecs = bvecs.T

    b0_idx = np.where(bvals < 50)[0]
    dwi_idx = np.where(bvals >= 50)[0]
    S0_ref = np.mean(data[..., b0_idx], axis=-1)

    # Create SimpleITK reference b0 image
    sp = tuple(float(z) for z in img.header.get_zooms()[:3])
    fixed = sitk.GetImageFromArray(S0_ref.transpose(2, 1, 0))
    fixed.SetSpacing(sp)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=24)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.25, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-3, numberOfIterations=40)
    reg.SetOptimizerScalesFromPhysicalShift()

    corr_dwi = np.empty((data.shape[0], data.shape[1], data.shape[2], len(dwi_idx)), dtype=np.float32)
    rot_bvecs = np.empty((len(dwi_idx), 3), dtype=np.float64)
    trans_mm = []
    rot_deg = []

    for k, vi in enumerate(dwi_idx):
        mov = sitk.GetImageFromArray(data[..., vi].transpose(2, 1, 0))
        mov.SetSpacing(sp)
        tx = sitk.Euler3DTransform()
        tx.SetCenter([sp[0] * data.shape[0] / 2.0, sp[1] * data.shape[1] / 2.0, sp[2] * data.shape[2] / 2.0])
        reg.SetInitialTransform(tx, inPlace=True)
        try:
            final_tx = reg.Execute(fixed, mov)
            res = sitk.Resample(mov, fixed, final_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            corr_dwi[..., k] = sitk.GetArrayFromImage(res).transpose(2, 1, 0)
            tr = np.array(final_tx.GetTranslation(), float)
            angles = np.degrees(np.array([final_tx.GetAngleX(), final_tx.GetAngleY(), final_tx.GetAngleZ()], float))
            trans_mm.append(float(np.linalg.norm(tr)))
            rot_deg.append(float(np.linalg.norm(angles)))
            R = np.array(final_tx.GetMatrix(), float).reshape(3, 3)
            g = bvecs[vi]
            gn = np.linalg.norm(g)
            g = g / gn if gn > 0 else g
            # Rotate gradient vector consistently with rigid transform
            rot_bvecs[k] = R.T @ g
        except Exception:
            corr_dwi[..., k] = data[..., vi]
            rot_bvecs[k] = bvecs[vi]
            trans_mm.append(0.0)
            rot_deg.append(0.0)

    # Fit DTI on motion-corrected DWI + rotated bvecs
    pos = S0_ref[S0_ref > 0]
    thr = np.percentile(pos, 25) * 0.5 if pos.size > 0 else 1.0
    mask = S0_ref > max(thr, 1.0)
    bv = bvals[dwi_idx]
    g = rot_bvecs
    gn = np.linalg.norm(g, axis=1, keepdims=True)
    gn[gn == 0] = 1.0
    g = g / gn
    B = np.column_stack(
        [
            bv * g[:, 0] ** 2, bv * g[:, 1] ** 2, bv * g[:, 2] ** 2,
            2.0 * bv * g[:, 0] * g[:, 1], 2.0 * bv * g[:, 0] * g[:, 2], 2.0 * bv * g[:, 1] * g[:, 2],
        ]
    )
    pinv_B = np.linalg.pinv(B)
    idx = np.where(mask)
    S_dwi = np.clip(corr_dwi[idx], 1.0, None)
    S0_v = np.clip(S0_ref[idx], 1.0, None)[:, None]
    D_vec = (-np.log(S_dwi / S0_v)) @ pinv_B.T
    T = np.zeros((D_vec.shape[0], 3, 3), dtype=np.float32)
    T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = D_vec[:, 0], D_vec[:, 1], D_vec[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = D_vec[:, 3]
    T[:, 0, 2] = T[:, 2, 0] = D_vec[:, 4]
    T[:, 1, 2] = T[:, 2, 1] = D_vec[:, 5]
    evals = np.clip(np.linalg.eigvalsh(T), 1e-7, 5e-3)
    md_v = np.mean(evals, axis=1)
    num = np.sqrt(1.5 * ((evals[:, 0] - md_v) ** 2 + (evals[:, 1] - md_v) ** 2 + (evals[:, 2] - md_v) ** 2))
    den = np.sqrt(evals[:, 0] ** 2 + evals[:, 1] ** 2 + evals[:, 2] ** 2) + 1e-12
    fa_v = np.clip(num / den, 0.0, 1.0)

    fa = np.zeros(S0_ref.shape, dtype=np.float32)
    md = np.zeros(S0_ref.shape, dtype=np.float32)
    fa[idx] = fa_v
    md[idx] = md_v * 1000.0
    fa_p = out_dir / "fa_mc.nii.gz"
    md_p = out_dir / "md_mc.nii.gz"
    nib.save(nib.Nifti1Image(fa, img.affine), str(fa_p))
    nib.save(nib.Nifti1Image(md, img.affine), str(md_p))
    return fa_p, md_p, float(np.mean(trans_mm)), float(np.max(trans_mm)), float(np.mean(rot_deg))


ba_sitk, t1_masks, hcp_masks = load_masks()
ref_hcp_p = TMP_ROOT / "ref_hcp_3d.nii.gz"
mni_mask_sitk = sitk.ReadImage(str(TMP_ROOT / "mni_t1_2mm.nii.gz"))
mni_res = sitk.Resample(mni_mask_sitk, ba_sitk, sitk.Transform(), sitk.sitkLinear, 0.0)
mni_arr = sitk.GetArrayFromImage(mni_res).transpose(2, 1, 0)
brain_mask_1mm = mni_arr > np.percentile(mni_arr[mni_arr > 0], 25)

vbm_rows = []
dti_mc_rows = []

for i, r in feats_orig.iterrows():
    sid = r["sub_id"]
    subj = r["subject"]
    wdir = TMP_ROOT / sid

    # 1) T1 Modulated GM (VBM proxy) on all 34 subjects
    t1_mni_s = sitk.ReadImage(str(wdir / "t1_in_mni.nii.gz"))
    t1_1mm = sitk.GetArrayFromImage(
        sitk.Resample(t1_mni_s, ba_sitk, sitk.Transform(), sitk.sitkLinear, 0.0)
    ).transpose(2, 1, 0)
    logj_s = sitk.ReadImage(str(wdir / "logj_2mm.nii.gz"))
    logj_1mm = sitk.GetArrayFromImage(
        sitk.Resample(logj_s, ba_sitk, sitk.Transform(), sitk.sitkLinear, 0.0)
    ).transpose(2, 1, 0)
    jac_1mm = np.exp(np.clip(logj_1mm, -1.5, 1.5))

    gm_prob = np.zeros_like(t1_1mm, dtype=np.float32)
    gm_prob[brain_mask_1mm] = gmm_3class_gm_prob(t1_1mm[brain_mask_1mm])
    mod_gm = gm_prob * jac_1mm

    vrec = {"sub_id": sid, "subject": subj}
    for k, mk in t1_masks.items():
        vrec[k] = round(float(np.mean(mod_gm[mk])), 5)
    vrec["VBM_FPM_Composite"] = round(float(np.mean([vrec["VBM_PFC"], vrec["VBM_Motor"], vrec["VBM_Parietal"]])), 5)
    vbm_rows.append(vrec)

    # 2) DTI Motion Correction + bvec rotation on all 18 homogeneous 60-dir subjects
    if bool(r["dti_60dir_ok"]):
        qrow = qc_mri[qc_mri["sub_id"] == sid].iloc[0]
        dti_src = Path(qrow["dti_path"])
        bval_src = Path(str(dti_src).replace(".nii.gz", ".bval"))
        bvec_src = Path(str(dti_src).replace(".nii.gz", ".bvec"))
        fa_p, md_p, mean_tr, max_tr, mean_rot = motion_correct_dti_and_fit(dti_src, bval_src, bvec_src, wdir)

        fa_mni = wdir / "fa_mc_in_hcp.nii.gz"
        md_mni = wdir / "md_mc_in_hcp.nii.gz"
        for inp, outp in [(fa_p, fa_mni), (md_p, md_mni)]:
            subprocess.run(
                [
                    str(ANTS_APPLY), "-d", "3", "-i", str(inp), "-r", str(ref_hcp_p), "-o", str(outp),
                    "-n", "Linear",
                    "-t", str(wdir / "t1_to_mni_1Warp.nii.gz"),
                    "-t", str(wdir / "t1_to_mni_0GenericAffine.mat"),
                    "-t", str(wdir / "b0_to_t1_0GenericAffine.mat"),
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )

        fa_arr = nib.load(str(fa_mni)).get_fdata(dtype=np.float32)
        md_arr = nib.load(str(md_mni)).get_fdata(dtype=np.float32)
        wm_ok = fa_arr > 0.20
        drec = {
            "sub_id": sid,
            "subject": subj,
            "mean_trans_mm": round(mean_tr, 3),
            "max_trans_mm": round(max_tr, 3),
            "mean_rot_deg": round(mean_rot, 3),
        }
        for tn, tm in hcp_masks.items():
            mk = tm & wm_ok
            drec[f"FA_mc_{tn}"] = round(float(np.mean(fa_arr[mk])), 5) if mk.sum() >= 20 else np.nan
            drec[f"MD_mc_{tn}"] = round(float(np.mean(md_arr[mk])), 5) if mk.sum() >= 20 else np.nan
        drec["FA_mc_SLF"] = round(float(np.nanmean([drec["FA_mc_SLF_L"], drec["FA_mc_SLF_R"]])), 5)
        drec["FA_mc_CST"] = round(float(np.nanmean([drec["FA_mc_CST_L"], drec["FA_mc_CST_R"]])), 5)
        drec["MD_mc_SLF"] = round(float(np.nanmean([drec["MD_mc_SLF_L"], drec["MD_mc_SLF_R"]])), 5)
        drec["MD_mc_CST"] = round(float(np.nanmean([drec["MD_mc_CST_L"], drec["MD_mc_CST_R"]])), 5)
        drec["MD_mc_CC"] = drec["MD_mc_Corpus_Callosum"]
        drec["FA_mc_CC"] = drec["FA_mc_Corpus_Callosum"]
        drec["WM_mc_Composite_FA"] = round(
            float(np.nanmean([drec["FA_mc_SLF"], drec["FA_mc_CC"], drec["FA_mc_CorticoStriatal_L"], drec["FA_mc_CorticoStriatal_R"], drec["FA_mc_Corticothalamic_L"], drec["FA_mc_Corticothalamic_R"]])), 5
        )
        drec["WM_mc_Composite_MD"] = round(
            float(np.nanmean([drec["MD_mc_SLF"], drec["MD_mc_CC"], drec["MD_mc_CorticoStriatal_L"], drec["MD_mc_CorticoStriatal_R"], drec["MD_mc_Corticothalamic_L"], drec["MD_mc_Corticothalamic_R"]])), 5
        )
        dti_mc_rows.append(drec)
        print(f"DTI_MC {sid} {subj}: trans={mean_tr:.2f}mm (max {max_tr:.2f}), rot={mean_rot:.2f}deg | FA_CC={drec['FA_mc_CC']:.4f}, MD_SLF={drec['MD_mc_SLF']:.4f}", flush=True)

vbm_df = pd.DataFrame(vbm_rows)
dti_mc_df = pd.DataFrame(dti_mc_rows)
vbm_df.to_csv(P1_DIR / "t1_modulated_gm_vbm_34.csv", index=False, encoding="utf-8-sig")
dti_mc_df.to_csv(P1_DIR / "dti_motion_corrected_18.csv", index=False, encoding="utf-8-sig")

# Cross-validation check: Pre- vs Post-motion-correction DTI & TBM vs Modulated VBM
m_all = master_v4.merge(vbm_df.drop(columns=["sub_id"]), on="subject", how="left").merge(
    dti_mc_df.drop(columns=["sub_id"]), on="subject", how="left"
)
print("\n=== PHASE I HARDENING CROSS-VALIDATION ===")
for c1, c2, lbl in [
    ("FA_Corpus_Callosum", "FA_mc_CC", "DTI Pre-MC vs Post-MC FA_CC"),
    ("MD_SLF", "MD_mc_SLF", "DTI Pre-MC vs Post-MC MD_SLF"),
    ("MD_CST", "MD_mc_CST", "DTI Pre-MC vs Post-MC MD_CST"),
    ("GM_Striatum_BG_logJ_nl", "VBM_Striatum_BG", "T1 TBM vs Modulated VBM Striatum"),
    ("GM_FPM_Composite_logJ_nl", "VBM_FPM_Composite", "T1 TBM vs Modulated VBM FPM"),
]:
    sub = m_all[[c1, c2]].dropna()
    rp, _ = pearsonr(sub[c1], sub[c2])
    rs, _ = spearmanr(sub[c1], sub[c2])
    print(f"  {lbl} (n={len(sub)}): r={rp:.4f}, rho={rs:.4f}")

print("\n=== KEY REPLICATED FINDINGS AFTER HARDENING ===")
for sc, ep, lbl in [
    ("VBM_Striatum_BG", "tddr_cbsi_Motor_threeway", "VBM Striatum vs Motor 3-Way"),
    ("VBM_Striatum_BG", "tddr_cbsi_PFC_threeway", "VBM Striatum vs PFC 3-Way"),
    ("VBM_PFC", "WholeNet_coh_ON_minus_OFF", "VBM PFC vs WholeNet_coh ON-OFF"),
    ("VBM_FPM_Composite", "median_cycle_s_ON_minus_OFF_pct", "VBM FPM vs Cycle Speedup"),
    ("MD_mc_CST", "tddr_cbsi_PFC_threeway", "Motion-Corrected MD_CST vs PFC 3-Way"),
    ("MD_mc_SLF", "tddr_cbsi_PFC_threeway", "Motion-Corrected MD_SLF vs PFC 3-Way"),
    ("MD_mc_CC", "updrs_imp_pct", "Motion-Corrected MD_CC vs ΔUPDRS%"),
    ("MD_mc_CST", "updrs_imp_pct", "Motion-Corrected MD_CST vs ΔUPDRS%"),
]:
    sub = m_all[[sc, ep]].dropna()
    rp, pp = pearsonr(sub[sc], sub[ep])
    rs, ps = spearmanr(sub[sc], sub[ep])
    print(f"  {lbl} (n={len(sub)}): r={rp:.3f} (p={pp:.4f}) | rho={rs:.3f} (p={ps:.4f})")
