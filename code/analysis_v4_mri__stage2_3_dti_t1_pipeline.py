from study_paths import configured_path
# -*- coding: utf-8 -*-
import os, sys, shutil, subprocess, argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk

warnings.filterwarnings("ignore")

ANTS_BIN = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/ANTs'))
ANTS_REG = ANTS_BIN / "antsRegistration.exe"
ANTS_APPLY = ANTS_BIN / "antsApplyTransforms.exe"
MNI_T1_FULL = Path(configured_path('PD_LEADDBS_ROOT', 'templates/space/MNI152NLin2009bAsym/t1.nii'))
HCP842_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/HCP842_tractography.nii.gz'))
BRODMANN_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.nii.gz'))
BRODMANN_TXT = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.txt'))
ATAG_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/ATAG_basal_ganglia.nii.gz'))

V4_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri'))
TMP_ROOT = Path(configured_path('PD_MRI_TMP', ''))
TMP_ROOT.mkdir(parents=True, exist_ok=True)


def ensure_mni_2mm():
    out_p = TMP_ROOT / "mni_t1_2mm.nii.gz"
    if out_p.exists():
        return out_p
    img = sitk.ReadImage(str(MNI_T1_FULL))
    orig_sp = img.GetSpacing()
    orig_sz = img.GetSize()
    new_sp = (2.0, 2.0, 2.0)
    new_sz = [int(round(orig_sz[i] * orig_sp[i] / new_sp[i])) for i in range(3)]
    res = sitk.Resample(
        img,
        new_sz,
        sitk.Transform(),
        sitk.sitkLinear,
        img.GetOrigin(),
        new_sp,
        img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )
    sitk.WriteImage(res, str(out_p))
    return out_p


def fit_dti_fa_md(dti_nii, bval_p, bvec_p, out_dir):
    img = nib.load(str(dti_nii))
    data = img.get_fdata(dtype=np.float32)
    bvals = np.fromstring(Path(bval_p).read_text().strip(), sep=" ")
    bvecs = np.loadtxt(str(bvec_p))
    if bvecs.shape[0] == 3 and bvecs.shape[1] == len(bvals):
        bvecs = bvecs.T  # (N, 3)

    b0_mask = bvals < 50
    dwi_mask = bvals >= 50
    S0 = np.mean(data[..., b0_mask], axis=-1)
    # Brain/foreground mask from S0
    pos = S0[S0 > 0]
    thr = np.percentile(pos, 25) * 0.5 if pos.size > 0 else 1.0
    mask = S0 > max(thr, 1.0)

    # Build design matrix B: [b*gx^2, b*gy^2, b*gz^2, 2*b*gx*gy, 2*b*gx*gz, 2*b*gy*gz]
    g = bvecs[dwi_mask]
    bv = bvals[dwi_mask]
    # Normalize unit gradient vectors
    gn = np.linalg.norm(g, axis=1, keepdims=True)
    gn[gn == 0] = 1.0
    g = g / gn
    B = np.column_stack(
        [
            bv * g[:, 0] ** 2,
            bv * g[:, 1] ** 2,
            bv * g[:, 2] ** 2,
            2.0 * bv * g[:, 0] * g[:, 1],
            2.0 * bv * g[:, 0] * g[:, 2],
            2.0 * bv * g[:, 1] * g[:, 2],
        ]
    )
    pinv_B = np.linalg.pinv(B)  # (6, N_dwi)

    idx = np.where(mask)
    S_dwi = np.clip(data[idx][:, dwi_mask], 1.0, None)
    S0_v = np.clip(S0[idx], 1.0, None)[:, None]
    Y = -np.log(S_dwi / S0_v)  # (N_vox, N_dwi)
    D_vec = Y @ pinv_B.T  # (N_vox, 6)

    # Assemble 3x3 symmetric tensors and eigendecompose
    T = np.zeros((D_vec.shape[0], 3, 3), dtype=np.float32)
    T[:, 0, 0] = D_vec[:, 0]
    T[:, 1, 1] = D_vec[:, 1]
    T[:, 2, 2] = D_vec[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = D_vec[:, 3]
    T[:, 0, 2] = T[:, 2, 0] = D_vec[:, 4]
    T[:, 1, 2] = T[:, 2, 1] = D_vec[:, 5]

    evals = np.linalg.eigvalsh(T)  # ascending
    evals = np.clip(evals, 1e-7, 5e-3)
    md_v = np.mean(evals, axis=1)
    num = np.sqrt(
        1.5
        * (
            (evals[:, 0] - md_v) ** 2
            + (evals[:, 1] - md_v) ** 2
            + (evals[:, 2] - md_v) ** 2
        )
    )
    den = np.sqrt(evals[:, 0] ** 2 + evals[:, 1] ** 2 + evals[:, 2] ** 2) + 1e-12
    fa_v = np.clip(num / den, 0.0, 1.0)

    fa = np.zeros(S0.shape, dtype=np.float32)
    md = np.zeros(S0.shape, dtype=np.float32)
    fa[idx] = fa_v
    md[idx] = md_v * 1000.0  # 10^-3 mm^2/s

    aff = img.affine
    b0_p = out_dir / "b0.nii.gz"
    fa_p = out_dir / "fa.nii.gz"
    md_p = out_dir / "md.nii.gz"
    nib.save(nib.Nifti1Image(S0.astype(np.float32), aff), str(b0_p))
    nib.save(nib.Nifti1Image(fa, aff), str(fa_p))
    nib.save(nib.Nifti1Image(md, aff), str(md_p))
    return b0_p, fa_p, md_p


def compute_log_jacobian_from_warp(warp_nii_p, affine_mat_p):
    """Compute local volume index = log(det(J_warp)) + log(det(A_inv)) in MNI space.
    Note: ANTs forward warp maps fixed(MNI) -> moving(subject), so det(I + dU/dx) > 1 means
    subject tissue is LARGER than MNI template at that voxel!"""
    w_img = nib.load(str(warp_nii_p))
    w = np.squeeze(w_img.get_fdata(dtype=np.float32))  # (X, Y, Z, 3) in mm
    sp = w_img.header.get_zooms()[:3]
    # Displacement gradients d(u_i)/d(x_j)
    dux_dx, dux_dy, dux_dz = np.gradient(w[..., 0], sp[0], sp[1], sp[2])
    duy_dx, duy_dy, duy_dz = np.gradient(w[..., 1], sp[0], sp[1], sp[2])
    duz_dx, duz_dy, duz_dz = np.gradient(w[..., 2], sp[0], sp[1], sp[2])
    j00, j01, j02 = 1.0 + dux_dx, dux_dy, dux_dz
    j10, j11, j12 = duy_dx, 1.0 + duy_dy, duy_dz
    j20, j21, j22 = duz_dx, duz_dy, 1.0 + duz_dz
    det_warp = (
        j00 * (j11 * j22 - j12 * j21)
        - j01 * (j10 * j22 - j12 * j20)
        + j02 * (j10 * j21 - j11 * j20)
    )
    det_warp = np.clip(det_warp, 0.1, 10.0)
    log_j_nl = np.log(det_warp).astype(np.float32)

    # Read affine determinant from ITK .mat via SimpleITK
    tx = sitk.ReadTransform(str(affine_mat_p))
    M = np.array(tx.GetMatrix(), float).reshape(3, 3)
    det_aff = float(abs(np.linalg.det(M)))
    log_det_aff = float(np.log(max(det_aff, 0.1)))
    return nib.Nifti1Image(log_j_nl, w_img.affine), log_det_aff


def load_atlas_masks():
    # Brodmann labels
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
        "GM_PFC": ba_mask(["BA9", "BA10", "BA11", "BA44", "BA45", "BA46", "BA47"]),
        "GM_Motor": ba_mask(["BA4", "BA6"]),
        "GM_Parietal": ba_mask(["BA5", "BA7", "BA39", "BA40"]),
        "GM_Occipital": ba_mask(["BA17", "BA18", "BA19"]),
    }

    atag_img = nib.load(str(ATAG_PATH))
    atag_dat = np.round(atag_img.get_fdata()).astype(int)
    # Note ATAG origin is [78, 76, -50] (LPS/flipped x,y vs Brodmann [-78, -112, -50]); resample ATAG onto Brodmann grid via SimpleITK!
    ba_sitk = sitk.ReadImage(str(BRODMANN_PATH))
    atag_sitk = sitk.ReadImage(str(ATAG_PATH))
    atag_res = sitk.Resample(atag_sitk, ba_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    atag_arr = np.round(sitk.GetArrayFromImage(atag_res)).transpose(2, 1, 0).astype(int)
    t1_masks["GM_Striatum_BG"] = np.isin(atag_arr, [7, 8, 9, 10, 11, 12])  # Striatum + GPe + GPi
    t1_masks["GM_SN_STN"] = np.isin(atag_arr, [3, 4, 5, 6])  # SN + STN

    # HCP842 tract masks (4D: 157x189x136x80)
    hcp_img = nib.load(str(HCP842_PATH))
    hcp_dat = hcp_img.get_fdata(dtype=np.float32)
    tract_defs = {
        "SLF_L": [34],
        "SLF_R": [35],
        "Corpus_Callosum": [43],
        "CST_L": [4],
        "CST_R": [5],
        "CorticoStriatal_L": [2],
        "CorticoStriatal_R": [3],
        "Corticothalamic_L": [6],
        "Corticothalamic_R": [7],
    }
    hcp_masks = {}
    for name, idxs in tract_defs.items():
        m = np.zeros(hcp_dat.shape[:3], dtype=bool)
        for k in idxs:
            m |= hcp_dat[..., k] > 0.1
        hcp_masks[name] = m
    return ba_sitk, t1_masks, hcp_masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    mni_2mm = ensure_mni_2mm()
    ba_sitk, t1_masks, hcp_masks = load_atlas_masks()
    ref_hcp_p = TMP_ROOT / "ref_hcp_3d.nii.gz"
    if not ref_hcp_p.exists():
        hi = nib.load(str(HCP842_PATH))
        nib.save(nib.Nifti1Image(hi.get_fdata(dtype=np.float32)[..., 0], hi.affine), str(ref_hcp_p))

    qc = pd.read_csv(V4_ROOT / "mri_qc_audit.csv")
    todo = qc[qc["t1_ok"] == True].copy().reset_index(drop=True)
    if args.limit > 0:
        todo = todo.head(args.limit)

    out_csv = V4_ROOT / "mri_dti_t1_features.csv"
    done_map = {}
    if out_csv.exists() and args.limit == 0:
        prev = pd.read_csv(out_csv)
        for _, pr in prev.iterrows():
            done_map[pr["sub_id"]] = pr.to_dict()

    results = []
    for i, r in todo.iterrows():
        sid = r["sub_id"]
        subj = r["subject"]
        if sid in done_map and args.limit == 0:
            results.append(done_map[sid])
            continue

        wdir = TMP_ROOT / sid
        wdir.mkdir(parents=True, exist_ok=True)
        t1_local = wdir / "t1.nii.gz"
        if not t1_local.exists():
            shutil.copy2(r["t1_path"], t1_local)

        # 1) ANTs Rigid + Affine + SyN: T1 -> MNI 2mm
        aff_mat = wdir / "t1_to_mni_0GenericAffine.mat"
        warp_nii = wdir / "t1_to_mni_1Warp.nii.gz"
        if not warp_nii.exists():
            cmd = [
                str(ANTS_REG),
                "-d", "3",
                "--float", "1",
                "-o", f"[{wdir / 't1_to_mni_'},{wdir / 't1_in_mni.nii.gz'}]",
                "-n", "Linear",
                "-u", "1",
                "-w", "[0.005,0.995]",
                "-r", f"[{mni_2mm},{t1_local},1]",
                "-t", "Rigid[0.1]",
                "-m", f"MI[{mni_2mm},{t1_local},1,32,Regular,0.25]",
                "-c", "[200x100x50,1e-6,10]",
                "-f", "4x2x1",
                "-s", "2x1x0vox",
                "-t", "Affine[0.1]",
                "-m", f"MI[{mni_2mm},{t1_local},1,32,Regular,0.25]",
                "-c", "[200x100x50,1e-6,10]",
                "-f", "4x2x1",
                "-s", "2x1x0vox",
                "-t", "SyN[0.15,3,0]",
                "-m", f"CC[{mni_2mm},{t1_local},1,4]",
                "-c", "[40x20x0,1e-6,10]",
                "-f", "4x2x1",
                "-s", "2x1x0vox",
            ]
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

        # 2) Compute TBM log-Jacobian in Brodmann 1mm MNI grid
        logj_img, log_det_aff = compute_log_jacobian_from_warp(warp_nii, aff_mat)
        logj_p = wdir / "logj_2mm.nii.gz"
        nib.save(logj_img, str(logj_p))
        logj_sitk = sitk.ReadImage(str(logj_p))
        logj_res = sitk.Resample(logj_sitk, ba_sitk, sitk.Transform(), sitk.sitkLinear, 0.0)
        logj_arr = sitk.GetArrayFromImage(logj_res).transpose(2, 1, 0)

        rec = {
            "sub_id": sid,
            "subject": subj,
            "t1_ok": True,
            "dti_60dir_ok": bool(r["dti_homogeneous_60dir"]),
            "T1_log_affine_scale": round(log_det_aff, 5),
        }
        for k, mk in t1_masks.items():
            # Total local volume index = nonlinear log-Jacobian + global affine log-det
            val_nl = float(np.mean(logj_arr[mk]))
            rec[f"{k}_logJ_nl"] = round(val_nl, 5)
            rec[f"{k}_logJ_total"] = round(val_nl + log_det_aff, 5)
        rec["GM_FPM_Composite_logJ_nl"] = round(
            float(np.mean([rec["GM_PFC_logJ_nl"], rec["GM_Motor_logJ_nl"], rec["GM_Parietal_logJ_nl"]])), 5
        )
        rec["GM_FPM_Composite_logJ_total"] = round(
            float(np.mean([rec["GM_PFC_logJ_total"], rec["GM_Motor_logJ_total"], rec["GM_Parietal_logJ_total"]])), 5
        )

        # 3) If homogeneous 60-dir DTI, fit FA/MD, rigid b0->T1, warp to HCP842 MNI grid
        if bool(r["dti_homogeneous_60dir"]):
            dti_src = Path(r["dti_path"])
            bval_src = Path(str(dti_src).replace(".nii.gz", ".bval"))
            bvec_src = Path(str(dti_src).replace(".nii.gz", ".bvec"))
            b0_p, fa_p, md_p = fit_dti_fa_md(dti_src, bval_src, bvec_src, wdir)

            b0_mat = wdir / "b0_to_t1_0GenericAffine.mat"
            if not b0_mat.exists():
                cmd_b0 = [
                    str(ANTS_REG),
                    "-d", "3",
                    "--float", "1",
                    "-o", f"[{wdir / 'b0_to_t1_'},{wdir / 'b0_in_t1.nii.gz'}]",
                    "-n", "Linear",
                    "-r", f"[{t1_local},{b0_p},1]",
                    "-t", "Rigid[0.1]",
                    "-m", f"MI[{t1_local},{b0_p},1,32,Regular,0.25]",
                    "-c", "[200x100x50,1e-6,10]",
                    "-f", "4x2x1",
                    "-s", "2x1x0vox",
                ]
                subprocess.run(cmd_b0, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

            fa_mni = wdir / "fa_in_hcp.nii.gz"
            md_mni = wdir / "md_in_hcp.nii.gz"
            for inp, outp in [(fa_p, fa_mni), (md_p, md_mni)]:
                cmd_ap = [
                    str(ANTS_APPLY),
                    "-d", "3",
                    "-i", str(inp),
                    "-r", str(ref_hcp_p),
                    "-o", str(outp),
                    "-n", "Linear",
                    "-t", str(warp_nii),
                    "-t", str(aff_mat),
                    "-t", str(b0_mat),
                ]
                subprocess.run(cmd_ap, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

            fa_arr = nib.load(str(fa_mni)).get_fdata(dtype=np.float32)
            md_arr = nib.load(str(md_mni)).get_fdata(dtype=np.float32)
            wm_ok = fa_arr > 0.20

            for tname, tmask in hcp_masks.items():
                mk = tmask & wm_ok
                rec[f"FA_{tname}"] = round(float(np.mean(fa_arr[mk])), 5) if mk.sum() >= 20 else np.nan
                rec[f"MD_{tname}"] = round(float(np.mean(md_arr[mk])), 5) if mk.sum() >= 20 else np.nan

            # Bilateral means & Pre-specified Fronto-Parietal-Motor WM Composite
            rec["FA_SLF"] = round(float(np.nanmean([rec["FA_SLF_L"], rec["FA_SLF_R"]])), 5)
            rec["FA_CST"] = round(float(np.nanmean([rec["FA_CST_L"], rec["FA_CST_R"]])), 5)
            rec["FA_CorticoStriatal"] = round(float(np.nanmean([rec["FA_CorticoStriatal_L"], rec["FA_CorticoStriatal_R"]])), 5)
            rec["FA_Corticothalamic"] = round(float(np.nanmean([rec["FA_Corticothalamic_L"], rec["FA_Corticothalamic_R"]])), 5)
            rec["MD_SLF"] = round(float(np.nanmean([rec["MD_SLF_L"], rec["MD_SLF_R"]])), 5)
            rec["MD_CST"] = round(float(np.nanmean([rec["MD_CST_L"], rec["MD_CST_R"]])), 5)
            rec["MD_CorticoStriatal"] = round(float(np.nanmean([rec["MD_CorticoStriatal_L"], rec["MD_CorticoStriatal_R"]])), 5)
            rec["MD_Corticothalamic"] = round(float(np.nanmean([rec["MD_Corticothalamic_L"], rec["MD_Corticothalamic_R"]])), 5)

            rec["WM_FPM_Composite_FA"] = round(
                float(np.nanmean([rec["FA_SLF"], rec["FA_Corpus_Callosum"], rec["FA_CorticoStriatal"], rec["FA_Corticothalamic"]])), 5
            )
            rec["WM_FPM_Composite_MD"] = round(
                float(np.nanmean([rec["MD_SLF"], rec["MD_Corpus_Callosum"], rec["MD_CorticoStriatal"], rec["MD_Corticothalamic"]])), 5
            )

        results.append(rec)
        if args.limit == 0:
            pd.DataFrame(results).to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(
            f"[{i+1:02d}/{len(todo)}] {sid} {subj} | GM_FPM={rec['GM_FPM_Composite_logJ_nl']:.4f} | "
            f"WM_FA={rec.get('WM_FPM_Composite_FA', np.nan)} CC_FA={rec.get('FA_Corpus_Callosum', np.nan)} SLF_FA={rec.get('FA_SLF', np.nan)} CST_FA={rec.get('FA_CST', np.nan)}",
            flush=True,
        )

    if args.limit == 0:
        pd.DataFrame(results).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("DONE STAGE2_3", len(results))


if __name__ == "__main__":
    main()
