from study_paths import configured_path
# -*- coding: utf-8 -*-
import os, re, json, subprocess, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

warnings.filterwarnings("ignore")

mri_root = Path(configured_path('PD_MRI_ROOT', ''))
dcm2niix = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dcm2nii/dcm2niix.exe'))
v4_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri'))
nifti_root = v4_root / "nifti"
nifti_root.mkdir(parents=True, exist_ok=True)

match_df = pd.read_csv(configured_path('PD_FNIRS_ROOT', '分析数据/近红外_核磁匹配_37人.csv'))


def pick_best_series(case_dirs, modality):
    cands = []
    for d in case_dirs:
        p = mri_root / d
        if not p.exists():
            continue
        for dp, dns, fns in os.walk(p):
            if len(fns) < 10:
                continue
            rel = str(Path(dp).relative_to(p))
            low = rel.lower()
            if "ctpost" in low or "ct_" in low or "localizer" in low or "scout" in low:
                continue
            if modality == "t1":
                if any(k in low for k in ["t1", "mprage", "bravo", "fspgr"]) and not any(
                    k in low for k in ["bold", "dti", "t2", "flair", "swi"]
                ):
                    # Prefer non-contrast 3D SAG/AX T1_pre with >=100 slices
                    score = len(fns)
                    if "t1c" in low or "contrast" in low or "+c" in low:
                        score -= 500
                    if "sag" in low or "mprage" in low or "3d" in low:
                        score += 50
                    cands.append((score, len(fns), Path(dp), f"{d}/{rel}"))
            elif modality == "dti":
                if any(k in low for k in ["dti", "diff", "dwi", "tensor"]) and not any(
                    k in low for k in ["adc", "trace", "fa_", "colfa", "exp"]
                ):
                    score = len(fns)
                    cands.append((score, len(fns), Path(dp), f"{d}/{rel}"))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return cands[0]


def run_dcm2niix(src_dir, out_dir, prefix):
    out_dir.mkdir(parents=True, exist_ok=True)
    # Skip if already converted
    existing = sorted(out_dir.glob(f"{prefix}*.nii.gz"))
    if existing:
        return existing[0]
    cmd = [str(dcm2niix), "-z", "y", "-b", "y", "-f", prefix, "-o", str(out_dir), str(src_dir)]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    produced = sorted(out_dir.glob(f"{prefix}*.nii.gz"), key=lambda p: p.stat().st_size, reverse=True)
    return produced[0] if produced else None


qc_rows = []
for idx, r in match_df.iterrows():
    subj = r["患者"]
    sid = f"sub_{idx+1:02d}"
    dirs_str = str(r["MRI病例目录"]) if pd.notna(r["MRI病例目录"]) else ""
    dirs = [d.strip() for d in dirs_str.split(";") if d.strip()]

    rec = {
        "sub_id": sid,
        "subject": subj,
        "has_mri_dir": len(dirs) > 0,
        "t1_ok": False,
        "t1_path": "",
        "t1_shape": "",
        "t1_zooms_mm": "",
        "t1_src": "",
        "dti_ok": False,
        "dti_path": "",
        "dti_shape": "",
        "dti_zooms_mm": "",
        "dti_n_vols": 0,
        "dti_n_b0": 0,
        "dti_n_dwi": 0,
        "dti_bmax": 0,
        "dti_has_bvec": False,
        "dti_homogeneous_60dir": False,
        "dti_src": "",
    }

    if not dirs:
        qc_rows.append(rec)
        continue

    sub_out = nifti_root / sid
    # T1
    t1_best = pick_best_series(dirs, "t1")
    if t1_best is not None:
        _, _, src_p, rel_lbl = t1_best
        rec["t1_src"] = rel_lbl
        nii_p = run_dcm2niix(src_p, sub_out / "t1", "T1w")
        if nii_p and nii_p.exists():
            img = nib.load(str(nii_p))
            sh = img.shape
            zm = [round(float(z), 2) for z in img.header.get_zooms()[:3]]
            rec["t1_ok"] = len(sh) >= 3 and min(sh[:3]) >= 64
            rec["t1_path"] = str(nii_p)
            rec["t1_shape"] = "x".join(map(str, sh))
            rec["t1_zooms_mm"] = "x".join(map(str, zm))

    # DTI
    dti_best = pick_best_series(dirs, "dti")
    if dti_best is not None:
        _, _, src_p, rel_lbl = dti_best
        rec["dti_src"] = rel_lbl
        nii_p = run_dcm2niix(src_p, sub_out / "dti", "DTI")
        if nii_p and nii_p.exists():
            img = nib.load(str(nii_p))
            sh = img.shape
            zm = [round(float(z), 2) for z in img.header.get_zooms()[:3]]
            bval_p = Path(str(nii_p).replace(".nii.gz", ".bval"))
            bvec_p = Path(str(nii_p).replace(".nii.gz", ".bvec"))
            n_vols = int(sh[3]) if len(sh) == 4 else 1
            n_b0, n_dwi, bmax = 0, 0, 0
            if bval_p.exists():
                bvals = np.fromstring(bval_p.read_text().strip(), sep=" ")
                if bvals.size > 0:
                    n_b0 = int(np.sum(bvals < 50))
                    n_dwi = int(np.sum(bvals >= 50))
                    bmax = int(np.round(np.max(bvals)))
            has_bv = bvec_p.exists() and bvec_p.stat().st_size > 20
            rec["dti_ok"] = (len(sh) == 4) and (n_dwi >= 6) and has_bv
            rec["dti_path"] = str(nii_p)
            rec["dti_shape"] = "x".join(map(str, sh))
            rec["dti_zooms_mm"] = "x".join(map(str, zm))
            rec["dti_n_vols"] = n_vols
            rec["dti_n_b0"] = n_b0
            rec["dti_n_dwi"] = n_dwi
            rec["dti_bmax"] = bmax
            rec["dti_has_bvec"] = has_bv
            rec["dti_homogeneous_60dir"] = rec["dti_ok"] and (n_dwi >= 55) and (900 <= bmax <= 1100)

    qc_rows.append(rec)
    print(
        f"[{idx+1:02d}/37] {sid} {subj}: T1={rec['t1_ok']}({rec['t1_shape']}) | DTI={rec['dti_ok']}(dwi={rec['dti_n_dwi']},b={rec['dti_bmax']})",
        flush=True,
    )

qc_df = pd.DataFrame(qc_rows)
qc_df.to_csv(v4_root / "mri_qc_audit.csv", index=False, encoding="utf-8-sig")

print("\n=== STAGE 1 MRI CONVERSION & QC SUMMARY ===")
print(f"T1w valid 3D       : {qc_df['t1_ok'].sum()} / 37")
print(f"DTI any valid >=6d : {qc_df['dti_ok'].sum()} / 37")
print(f"DTI homogeneous 60d: {qc_df['dti_homogeneous_60dir'].sum()} / 37")
print("\nDTI protocol breakdown:")
print(qc_df[qc_df["dti_ok"]][["sub_id", "subject", "dti_shape", "dti_zooms_mm", "dti_n_b0", "dti_n_dwi", "dti_bmax"]].to_string(index=False))
