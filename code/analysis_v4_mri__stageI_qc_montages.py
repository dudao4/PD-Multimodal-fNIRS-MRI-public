from study_paths import configured_path
# -*- coding: utf-8 -*-
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

V4_ROOT = Path(configured_path('PD_WORK_ROOT', 'analysis_v4_mri'))
QC_DIR = V4_ROOT / "phase1_qc_hardening"
QC_DIR.mkdir(parents=True, exist_ok=True)
TMP_ROOT = Path(configured_path('PD_MRI_TMP', ''))
HCP842_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/HCP842_tractography.nii.gz'))

feats = pd.read_csv(V4_ROOT / "mri_dti_t1_features.csv")
mni = nib.load(str(TMP_ROOT / "mni_t1_2mm.nii.gz")).get_fdata(dtype=np.float32)
mni_mask = mni > np.percentile(mni[mni > 0], 25)
z_t1 = mni.shape[2] // 2 + 4  # mid-axial slice through striatum/ventricles

hcp = nib.load(str(HCP842_PATH)).get_fdata(dtype=np.float32)
cc_mask = hcp[..., 43] > 0.15
slf_mask = (hcp[..., 34] > 0.15) | (hcp[..., 35] > 0.15)
cst_mask = (hcp[..., 4] > 0.15) | (hcp[..., 5] > 0.15)
z_dti = 78  # axial slice showing Corpus Callosum + SLF + CST clearly

qc_rows = []
t1_slices = []
dti_slices = []

for _, r in feats.iterrows():
    sid = r["sub_id"]
    subj = r["subject"]
    t1_p = TMP_ROOT / sid / "t1_in_mni.nii.gz"
    t1_dat = nib.load(str(t1_p)).get_fdata(dtype=np.float32)
    # Normalized cross-correlation within MNI brain mask
    a = mni[mni_mask]
    b = t1_dat[mni_mask]
    ncc = float(np.corrcoef(a, b)[0, 1]) if np.std(b) > 0 else np.nan
    t1_slices.append((sid, subj, ncc, np.rot90(t1_dat[:, :, z_t1])))

    fa_cc, fa_cst, fa_slf, fa_ok = np.nan, np.nan, np.nan, False
    if bool(r["dti_60dir_ok"]):
        fa_p = TMP_ROOT / sid / "fa_in_hcp.nii.gz"
        fa_dat = nib.load(str(fa_p)).get_fdata(dtype=np.float32)
        fa_cc = float(r["FA_Corpus_Callosum"])
        fa_cst = float(r["FA_CST"])
        fa_slf = float(r["FA_SLF"])
        fa_ok = True
        dti_slices.append((sid, subj, fa_cc, fa_cst, np.rot90(fa_dat[:, :, z_dti])))

    qc_rows.append(
        {
            "sub_id": sid,
            "subject": subj,
            "t1_mni_ncc": round(ncc, 4),
            "t1_qc_pass": bool(ncc >= 0.70),
            "dti_60dir_ok": fa_ok,
            "FA_CC": round(fa_cc, 4) if np.isfinite(fa_cc) else np.nan,
            "FA_SLF": round(fa_slf, 4) if np.isfinite(fa_slf) else np.nan,
            "FA_CST": round(fa_cst, 4) if np.isfinite(fa_cst) else np.nan,
        }
    )

qc_df = pd.DataFrame(qc_rows)
qc_df.to_csv(QC_DIR / "qc_registration_scores.csv", index=False, encoding="utf-8-sig")

# Fig QC1: 34 T1-MNI montage (6x6 grid) with MNI brain contour overlay
mni_contour = np.rot90(mni_mask[:, :, z_t1].astype(float))
fig, axes = plt.subplots(6, 6, figsize=(16, 16))
for ax, item in zip(axes.ravel(), t1_slices):
    sid, subj, ncc, sl = item
    vmax = np.percentile(sl[sl > 0], 98) if np.any(sl > 0) else 1.0
    ax.imshow(sl, cmap="gray", vmin=0, vmax=vmax)
    ax.contour(mni_contour, levels=[0.5], colors="#00e5ff", linewidths=0.7)
    ax.set_title(f"{sid} {subj}\nNCC={ncc:.3f}", fontsize=8, color="black" if ncc >= 0.75 else "red")
    ax.axis("off")
for ax in axes.ravel()[len(t1_slices) :]:
    ax.axis("off")
fig.suptitle("Phase I QC: All 34 3D-T1w Registered to MNI152 (Cyan = MNI Template Contour)", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(QC_DIR / "qc_fig1_34_t1_mni_montage.png", dpi=150)
plt.close(fig)

# Fig QC2: 18 DTI FA-in-HCP842 montage (3x6 grid) with CC (red) + SLF (cyan) + CST (lime) overlays
cc_c = np.rot90(cc_mask[:, :, z_dti].astype(float))
slf_c = np.rot90(slf_mask[:, :, z_dti].astype(float))
cst_c = np.rot90(cst_mask[:, :, z_dti].astype(float))
fig, axes = plt.subplots(3, 6, figsize=(16, 8.5))
for ax, item in zip(axes.ravel(), dti_slices):
    sid, subj, fa_cc, fa_cst, sl = item
    ax.imshow(sl, cmap="gray", vmin=0, vmax=0.85)
    ax.contour(cc_c, levels=[0.5], colors="#ff3b30", linewidths=0.7)
    ax.contour(slf_c, levels=[0.5], colors="#00e5ff", linewidths=0.7)
    ax.contour(cst_c, levels=[0.5], colors="#34c759", linewidths=0.7)
    ax.set_title(f"{sid} {subj}\nCC={fa_cc:.2f}, CST={fa_cst:.2f}", fontsize=8)
    ax.axis("off")
fig.suptitle("Phase I QC: All 18 60-Dir DTI FA in HCP842 MNI Space (Red=CC, Cyan=SLF, Green=CST)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(QC_DIR / "qc_fig2_18_dti_fa_hcp_montage.png", dpi=150)
plt.close(fig)

print("=== PHASE I REGISTRATION QC SUMMARY ===")
print(f"T1-MNI NCC: mean={qc_df['t1_mni_ncc'].mean():.4f}, min={qc_df['t1_mni_ncc'].min():.4f}, max={qc_df['t1_mni_ncc'].max():.4f}, pass(>=0.70)={qc_df['t1_qc_pass'].sum()}/34")
print("Lowest 5 T1-MNI NCC subjects:")
print(qc_df.sort_values("t1_mni_ncc").head(5)[["sub_id", "subject", "t1_mni_ncc"]].to_string(index=False))
print("\nDTI FA summary (n=18):")
print(qc_df[qc_df["dti_60dir_ok"]][["FA_CC", "FA_SLF", "FA_CST"]].describe().round(4).to_string())
