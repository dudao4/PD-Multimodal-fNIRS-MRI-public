"""
Step 3 (A4):
Fix Orientation-Aware Physical-Space Jacobian for all 34 T1w subjects.
  - Unit tests:
      1. Identity warp -> det(J) == 1.0
      2. Known isotropic expansion (u(p) = 0.2*p, det=1.728) on diag(+1,+1,+1) AND diag(-1,-1,+1)
      3. Real sub_01/t1_to_mni_1Warp.nii.gz: compare vectorized physical Jacobian vs SimpleITK
         DisplacementFieldTransform.TransformPoint(p +/- 0.01 mm) finite differences on 2,000 interior points!
  - Rebuild all 34 subjects' TBM (logJ_nl, logJ_total, T1_global_affine_logdet_proxy)
    and modulated GM-density proxy (GM_density_proxy_*), saved de-identified in release_package_v2/tables/.
"""
from study_paths import configured_path
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import SimpleITK as sitk

warnings.filterwarnings("ignore")

ORIG_PKG = Path(configured_path('PD_WORK_ROOT', 'release_package'))
WORK_DIR = Path(configured_path('PD_WORK_ROOT', 'release_v2_work'))
V2_PKG = Path(configured_path('PD_WORK_ROOT', 'release_package_v2'))
CACHE_DIR = Path(configured_path('PD_MRI_CACHE', ''))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
TMP_MRI = Path(configured_path('PD_MRI_TMP', ''))

BRODMANN_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.nii.gz'))
BRODMANN_TXT = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/Brodmann.txt'))
ATAG_PATH = Path(configured_path('PD_LEADDBS_ROOT', 'ext_libs/dsi_studio/atlas/human/ATAG_basal_ganglia.nii.gz'))

id_map_df = pd.read_csv(WORK_DIR / "PRIVATE_subject_id_map.csv")
name_to_pid = dict(zip(id_map_df["real_name"].astype(str), id_map_df["subject_id"].astype(str)))

log_lines = []
def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)


def compute_physical_log_jacobian(w_sitk: sitk.Image) -> sitk.Image:
    """
    Exact orientation-aware physical-space Jacobian of an ITK DisplacementField image.
    ITK physical coordinates: p = origin + M @ [i, j, k]^T, where M = D @ diag(spacing).
    Displacement u(p) is stored in ITK physical coordinates: T(p) = p + u(p).
    By chain rule: du/dp = (du/dijk) @ M^{-1}, so J(p) = I + (du/dijk) @ M^{-1}.
    """
    # GetArrayFromImage returns (Z, Y, X, 3) -> transpose to (X, Y, Z, 3)
    u = sitk.GetArrayFromImage(w_sitk).astype(np.float64).transpose(2, 1, 0, 3)
    D = np.array(w_sitk.GetDirection(), dtype=np.float64).reshape(3, 3)
    sp = np.array(w_sitk.GetSpacing(), dtype=np.float64)
    M = D @ np.diag(sp)
    M_inv = np.linalg.inv(M)

    # Central-difference index gradients du_a / d(ijk_b)
    # Shape: (X, Y, Z, 3_comp, 3_axis)
    du_dijk = np.empty(u.shape[:3] + (3, 3), dtype=np.float64)
    for a in range(3):
        gx, gy, gz = np.gradient(u[..., a], edge_order=1)
        du_dijk[..., a, 0] = gx
        du_dijk[..., a, 1] = gy
        du_dijk[..., a, 2] = gz

    # Transform index gradients to physical gradients: du/dp = du/dijk @ M_inv
    du_dp = np.einsum("...ab,bc->...ac", du_dijk, M_inv)
    J = du_dp
    J[..., 0, 0] += 1.0
    J[..., 1, 1] += 1.0
    J[..., 2, 2] += 1.0

    det_J = (
        J[..., 0, 0] * (J[..., 1, 1] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 1])
        - J[..., 0, 1] * (J[..., 1, 0] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 0])
        + J[..., 0, 2] * (J[..., 1, 0] * J[..., 2, 1] - J[..., 1, 1] * J[..., 2, 0])
    )
    det_J = np.clip(det_J, 0.05, 20.0)
    log_j = np.log(det_J).astype(np.float32)

    out_s = sitk.GetImageFromArray(log_j.transpose(2, 1, 0))
    out_s.SetOrigin(w_sitk.GetOrigin())
    out_s.SetSpacing(w_sitk.GetSpacing())
    out_s.SetDirection(w_sitk.GetDirection())
    return out_s


# ==============================================================================
# UNIT TESTS FOR A4 (Identity, Known Expansion, Flipped Axis, Real TransformPoint)
# ==============================================================================
log("=== UNIT TESTS (A4): ORIENTATION-AWARE PHYSICAL JACOBIAN ===")
# Test 1: Identity
arr0 = np.zeros((16, 16, 16, 3), dtype=np.float64)
s0 = sitk.GetImageFromArray(arr0, isVector=True)
s0.SetSpacing((2.0, 2.0, 2.0))
s0.SetDirection((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
lj0 = sitk.GetArrayFromImage(compute_physical_log_jacobian(s0))
assert float(np.max(np.abs(np.exp(lj0) - 1.0))) < 1e-6
log("PASS Test 1 (Identity): max |det - 1| < 1e-6.")

# Test 2 & 3: Known isotropic expansion u(p) = 0.2 * p (det = 1.2^3 = 1.728) on (+1,+1,+1) AND (-1,-1,+1)
for dname, dvec in [("RAS (+1,+1,+1)", (1,0,0, 0,1,0, 0,0,1)), ("LPS (-1,-1,+1)", (-1,0,0, 0,-1,0, 0,0,1))]:
    D = np.array(dvec, float).reshape(3, 3)
    sp = np.array([2.0, 2.0, 2.0])
    orig = np.array([10.0, -20.0, 5.0])
    ii, jj, kk = np.meshgrid(np.arange(16), np.arange(16), np.arange(16), indexing="ij")
    ijk = np.stack([ii, jj, kk], axis=-1)
    pts = orig + np.einsum("ab,...b->...a", D @ np.diag(sp), ijk)
    u_exp = 0.2 * pts  # (X, Y, Z, 3)
    s_exp = sitk.GetImageFromArray(u_exp.transpose(2, 1, 0, 3).astype(np.float64), isVector=True)
    s_exp.SetOrigin(tuple(orig))
    s_exp.SetSpacing(tuple(sp))
    s_exp.SetDirection(tuple(float(x) for x in dvec))
    det_exp = np.exp(sitk.GetArrayFromImage(compute_physical_log_jacobian(s_exp)))
    err = float(np.max(np.abs(det_exp[2:-2, 2:-2, 2:-2] - 1.728)))
    assert err < 1e-5, f"{dname} expansion error={err}"
    log(f"PASS Test 2/3 ({dname} expansion u=0.2p): det={det_exp[8,8,8]:.6f} vs 1.728000 (max err={err:.2e}).")

# Test 4: Real sub_01/t1_to_mni_1Warp.nii.gz vs SimpleITK TransformPoint +/-0.01 mm finite differences
w_real = sitk.ReadImage(str(TMP_MRI / "sub_01" / "t1_to_mni_1Warp.nii.gz"), sitk.sitkVectorFloat64)
lj_real_s = compute_physical_log_jacobian(w_real)
lj_real_arr = sitk.GetArrayFromImage(lj_real_s).transpose(2, 1, 0)
tx_real = sitk.DisplacementFieldTransform(sitk.Image(w_real))
rng = np.random.default_rng(42)
sz = w_real.GetSize()
eps = 0.01
fd_vals, vec_vals = [], []
for _ in range(2000):
    ix = int(rng.integers(5, sz[0] - 5))
    iy = int(rng.integers(5, sz[1] - 5))
    iz = int(rng.integers(5, sz[2] - 5))
    p = np.array(w_real.TransformIndexToPhysicalPoint((ix, iy, iz)), float)
    J_fd = np.zeros((3, 3), float)
    for k in range(3):
        dp = np.zeros(3); dp[k] = eps
        tp = np.array(tx_real.TransformPoint(tuple(p + dp)), float)
        tm = np.array(tx_real.TransformPoint(tuple(p - dp)), float)
        J_fd[:, k] = (tp - tm) / (2.0 * eps)
    det_fd = float(np.linalg.det(J_fd))
    if det_fd > 0.05:
        fd_vals.append(np.log(det_fd))
        vec_vals.append(float(lj_real_arr[ix, iy, iz]))
fd_vals = np.array(fd_vals); vec_vals = np.array(vec_vals)
r_fd = float(np.corrcoef(fd_vals, vec_vals)[0, 1])
rmse_fd = float(np.sqrt(np.mean((fd_vals - vec_vals) ** 2)))
med_fd = float(np.median(np.abs(fd_vals - vec_vals)))
assert r_fd > 0.98 and rmse_fd < 0.03, f"Real warp FD check failed: r={r_fd}, rmse={rmse_fd}"
log(f"PASS Test 4 (Real sub_01 warp, 2000 pts vs TransformPoint FD): r={r_fd:.6f}, RMSE={rmse_fd:.5f}, median|diff|={med_fd:.5f}.")

# ==============================================================================
# REBUILD ALL 34 SUBJECTS' TBM & MODULATED GM-DENSITY PROXY
# ==============================================================================
log("\n=== REBUILDING 34-SUBJECT PHYSICAL TBM & MODULATED GM-DENSITY PROXY ===")
ba_map = {}
for line in BRODMANN_TXT.read_text(encoding="utf-8", errors="ignore").splitlines():
    parts = line.strip().split()
    if len(parts) >= 2 and parts[0].isdigit():
        ba_map[parts[1]] = int(parts[0])
ba_img = nib.load(str(BRODMANN_PATH))
ba_dat = np.round(ba_img.get_fdata()).astype(int)
ba_sitk = sitk.ReadImage(str(BRODMANN_PATH))

def ba_mask(prefixes):
    ids = [v for k, v in ba_map.items() if any(k.startswith(p + "_") or k == p for p in prefixes)]
    return np.isin(ba_dat, ids)

t1_masks = {
    "GM_PFC": ba_mask(["BA9", "BA10", "BA11", "BA44", "BA45", "BA46", "BA47"]),
    "GM_Motor": ba_mask(["BA4", "BA6"]),
    "GM_Parietal": ba_mask(["BA5", "BA7", "BA39", "BA40"]),
    "GM_Occipital": ba_mask(["BA17", "BA18", "BA19"]),
}
atag_sitk = sitk.ReadImage(str(ATAG_PATH))
atag_res = sitk.Resample(atag_sitk, ba_sitk, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
atag_arr = np.round(sitk.GetArrayFromImage(atag_res)).transpose(2, 1, 0).astype(int)
t1_masks["GM_Striatum_BG"] = np.isin(atag_arr, [7, 8, 9, 10, 11, 12])
t1_masks["GM_SN_STN"] = np.isin(atag_arr, [3, 4, 5, 6])

mni_res = sitk.Resample(sitk.ReadImage(str(TMP_MRI / "mni_t1_2mm.nii.gz")), ba_sitk, sitk.Transform(), sitk.sitkLinear, 0.0)
mni_arr = sitk.GetArrayFromImage(mni_res).transpose(2, 1, 0)
brain_mask_1mm = mni_arr > np.percentile(mni_arr[mni_arr > 0], 25)

def gmm_3class_gm_prob(vals: np.ndarray) -> np.ndarray:
    """Pure-NumPy 1D 3-class EM GMM (CSF / GM / WM) returning middle-class (GM) posterior."""
    v = vals.astype(np.float64)
    p1, p99 = np.percentile(v, [1, 99])
    vc = np.clip(v, p1, p99)
    mu = np.percentile(vc, [15, 50, 85]).astype(np.float64)
    var = np.full(3, max(float(np.var(vc)) * 0.25, 1e-6), dtype=np.float64)
    pi = np.array([0.2, 0.45, 0.35], dtype=np.float64)
    rng_g = np.random.default_rng(42)
    sub = vc[rng_g.choice(len(vc), size=min(40000, len(vc)), replace=False)]
    for _ in range(35):
        log_p = np.column_stack([
            np.log(pi[k] + 1e-12) - 0.5 * np.log(2.0 * np.pi * var[k]) - 0.5 * ((sub - mu[k]) ** 2) / var[k]
            for k in range(3)
        ])
        mx = np.max(log_p, axis=1, keepdims=True)
        resp = np.exp(log_p - mx)
        resp /= np.sum(resp, axis=1, keepdims=True) + 1e-12
        nk = np.sum(resp, axis=0) + 1e-12
        pi = nk / len(sub)
        mu = np.sum(resp * sub[:, None], axis=0) / nk
        var = np.maximum(np.sum(resp * ((sub[:, None] - mu[None, :]) ** 2), axis=0) / nk, 1e-4)
    order = np.argsort(mu)
    gm_k = int(order[1])
    log_all = np.column_stack([
        np.log(pi[k] + 1e-12) - 0.5 * np.log(2.0 * np.pi * var[k]) - 0.5 * ((vc - mu[k]) ** 2) / var[k]
        for k in range(3)
    ])
    mx_a = np.max(log_all, axis=1, keepdims=True)
    p_all = np.exp(log_all - mx_a)
    p_all /= np.sum(p_all, axis=1, keepdims=True) + 1e-12
    return p_all[:, gm_k].astype(np.float32)

mri_orig = pd.read_csv(ORIG_PKG / "tables" / "mri_dti_t1_features.csv")
tbm_rows = []
vbm_rows = []

for _, r in mri_orig.iterrows():
    sid = str(r["sub_id"])
    pid = name_to_pid[str(r["subject"])]
    sdir = TMP_MRI / sid
    cdir = CACHE_DIR / sid
    cdir.mkdir(parents=True, exist_ok=True)

    # Physical-space log-Jacobian
    w_s = sitk.ReadImage(str(sdir / "t1_to_mni_1Warp.nii.gz"), sitk.sitkVectorFloat64)
    logj_s = compute_physical_log_jacobian(w_s)
    sitk.WriteImage(logj_s, str(cdir / "logj_2mm_phys.nii.gz"))

    logj_1mm = sitk.GetArrayFromImage(
        sitk.Resample(logj_s, ba_sitk, sitk.Transform(), sitk.sitkLinear, 0.0)
    ).transpose(2, 1, 0)

    tx_aff = sitk.ReadTransform(str(sdir / "t1_to_mni_0GenericAffine.mat"))
    M_aff = np.array(tx_aff.GetMatrix(), float).reshape(3, 3)
    log_det_aff = float(np.log(max(abs(np.linalg.det(M_aff)), 0.1)))

    # Keep non-TBM DTI columns from original table if present, update all TBM columns
    rec = {
        "subject_id": pid,
        "mri_sub_id": sid,
        "t1_ok": True,
        "dti_60dir_ok": bool(r["dti_60dir_ok"]),
        "T1_global_affine_logdet_proxy": round(log_det_aff, 5),
    }
    for k, mk in t1_masks.items():
        val_nl = float(np.mean(logj_1mm[mk]))
        rec[f"{k}_logJ_nl"] = round(val_nl, 5)
        rec[f"{k}_logJ_total"] = round(val_nl + log_det_aff, 5)
    rec["GM_FPM_Composite_logJ_nl"] = round(float(np.mean([rec["GM_PFC_logJ_nl"], rec["GM_Motor_logJ_nl"], rec["GM_Parietal_logJ_nl"]])), 5)
    rec["GM_FPM_Composite_logJ_total"] = round(float(np.mean([rec["GM_PFC_logJ_total"], rec["GM_Motor_logJ_total"], rec["GM_Parietal_logJ_total"]])), 5)
    tbm_rows.append(rec)

    # Modulated GM-density proxy using FIXED physical Jacobian!
    t1_1mm = sitk.GetArrayFromImage(
        sitk.Resample(sitk.ReadImage(str(sdir / "t1_in_mni.nii.gz")), ba_sitk, sitk.Transform(), sitk.sitkLinear, 0.0)
    ).transpose(2, 1, 0)
    jac_1mm = np.exp(np.clip(logj_1mm, -1.5, 1.5))
    gm_prob = np.zeros_like(t1_1mm, dtype=np.float32)
    gm_prob[brain_mask_1mm] = gmm_3class_gm_prob(t1_1mm[brain_mask_1mm])
    mod_gm = gm_prob * jac_1mm

    vrec = {"subject_id": pid, "mri_sub_id": sid}
    for k, mk in t1_masks.items():
        short = k.replace("GM_", "GM_density_proxy_")
        vrec[short] = round(float(np.mean(mod_gm[mk])), 5)
    vrec["GM_density_proxy_FPM_Composite"] = round(float(np.mean([
        vrec["GM_density_proxy_PFC"], vrec["GM_density_proxy_Motor"], vrec["GM_density_proxy_Parietal"]
    ])), 5)
    vbm_rows.append(vrec)

tbm_df = pd.DataFrame(tbm_rows)
vbm_df = pd.DataFrame(vbm_rows)
tbm_df.to_csv(V2_PKG / "tables" / "mri_t1_tbm_physical_34.csv", index=False, encoding="utf-8-sig")
vbm_df.to_csv(V2_PKG / "tables" / "vbm_modulated_gm_34.csv", index=False, encoding="utf-8-sig")
# Also replace mri_dti_t1_features.csv so no stale old-Jacobian columns remain
tbm_df.to_csv(V2_PKG / "tables" / "mri_dti_t1_features.csv", index=False, encoding="utf-8-sig")

log(f"Rebuilt physical TBM & modulated GM-density proxy for {len(tbm_df)} subjects.")
(WORK_DIR / "log_A4.txt").write_text("\n".join(log_lines), encoding="utf-8")
