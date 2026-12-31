import os
"""
Phase IV-Cortical Step 4:
Publication-Grade 300 DPI 3D MNI Cortical Surface Projection Maps
  - Smooth Gaussian/photon-sensitivity cortical projection (sigma = 14 mm) on MNI152 pial cortex
  - 3 views (Left Lateral, Dorsal, Right Lateral) for:
      Row 1: 47-ch Medication x Posture x Task 3-Way Interaction (TDDR+CBSI, N=37)
      Row 2: 47-ch 180-deg Turning - Straight Walk GLM (tddr_glm)
  - Plus Fig S4: 47x47 (1,081-edge) Individualized Cortical BOLD vs Sitting-Rest fNIRS Concordance (n=18)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

PKG = Path(__file__).resolve().parents[1]
PKG_FIG = PKG / "figures"
BRODMANN_PATH = Path(os.environ["PD_BRODMANN_ATLAS"])

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# 1. Load empirically verified Config B MNI coordinates (S1 = Right +x, CH46 = Left -13, CH47 = Right +16)
mni_ch = pd.read_csv(PKG / "tables" / "verified_mni_coords_47ch_ConfigB.csv").sort_values("channel")

# 2. Extract dense MNI152 cortical pial surface point cloud from Brodmann GM atlas (with sulcal shading!)
ba_img = nib.load(str(BRODMANN_PATH))
gm = (ba_img.get_fdata() > 0)
aff = ba_img.affine
# Smooth GM slightly for clean anatomical contour, extract outer cortical surface shell
gm_sm = gaussian_filter(gm.astype(np.float32), sigma=0.8) > 0.35
surf = gm_sm & (~binary_erosion(gm_sm, iterations=1))
ijk = np.argwhere(surf)
xyz = nib.affines.apply_affine(aff, ijk)  # (N_surf, 3) in MNI RAS mm

# Project each of the 47 scalp MNI coordinates onto the nearest cortical surface point
ch_xyz_scalp = mni_ch[["x", "y", "z"]].values
ch_xyz_cort = np.zeros_like(ch_xyz_scalp)
for j in range(47):
    d2 = np.sum((xyz - ch_xyz_scalp[j]) ** 2, axis=1)
    ch_xyz_cort[j] = xyz[np.argmin(d2)]

# Precompute Gaussian photon-sensitivity weights W (N_surf x 47), sigma = 14 mm
dists = np.sqrt(((xyz[:, None, :] - ch_xyz_cort[None, :, :]) ** 2).sum(axis=2))
W = np.exp(-0.5 * (dists / 14.0) ** 2)
cov = W.max(axis=1)  # coverage strength (0..1)
W_sum = W.sum(axis=1) + 1e-12

def project_to_cortex(ch_vals):
    # Sensitivity-weighted cortical surface interpolation; attenuate smoothly outside optode coverage
    val_surf = (W @ ch_vals) / W_sum
    return val_surf, cov

# Load 47-ch stats: Row 1 = 3-way interaction (tddr_cbsi); Row 2 = 180-deg Turning GLM (Mean_All4)
ch_v2 = pd.read_csv(PKG / "tables" / "stats_channels_v2.csv")
activation = ch_v2.query("pipeline == 'tddr_cbsi' and chrom == 'hbo'").sort_values("channel")
t47 = pd.read_csv(PKG / "tables" / "stats_turn_glm_47ch.csv")
turn = t47.query("pipeline == 'tddr_glm' and contrast == 'ALL_mean'").sort_values("channel")
for frame in (mni_ch, activation, turn):
    if frame.channel.tolist() != list(range(1, 48)):
        raise ValueError("Expected exactly one row per channel 1–47")
t_3way, q_3way = activation.t.values, activation.q_bh_47ch.values
t_turn, q_turn = turn.t.values, turn.q_47ch.values
n_sig = int((q_turn < .05).sum())
turn_limit = max(4.5, float(np.ceil(np.abs(t_turn).max())))

# Render crisp 2D orthographic cortical surface projections (Left Lateral, Dorsal, Right Lateral) with depth-sorted z-buffering!
def render_cortex_view(ax, xyz_pts, val_pts, cov_pts, ch_pts, ch_q, view, vmin, vmax, cmap_name="RdBu_r"):
    # Select hemisphere or full brain + orthographic projection coordinates (u, v, depth)
    if view == "left":
        m = xyz_pts[:, 0] <= 2.0
        u, v, depth = xyz_pts[m, 1], xyz_pts[m, 2], -xyz_pts[m, 0]  # Anterior right (+y), Superior up (+z), Lateral front (-x)
        cm_ch = ch_pts[:, 0] <= 2.0
        cu, cv = ch_pts[cm_ch, 1], ch_pts[cm_ch, 2]
        cq = ch_q[cm_ch]
        ax.set_xlim(-108, 78)
        ax.set_ylim(-55, 85)
        ax.set_title("Left Lateral", fontsize=8.5, pad=3)
    elif view == "right":
        m = xyz_pts[:, 0] >= -2.0
        u, v, depth = -xyz_pts[m, 1], xyz_pts[m, 2], xyz_pts[m, 0]  # Anterior left (-y), Superior up (+z), Lateral front (+x)
        cm_ch = ch_pts[:, 0] >= -2.0
        cu, cv = -ch_pts[cm_ch, 1], ch_pts[cm_ch, 2]
        cq = ch_q[cm_ch]
        ax.set_xlim(-78, 108)
        ax.set_ylim(-55, 85)
        ax.set_title("Right Lateral", fontsize=8.5, pad=3)
    else:  # dorsal (neurological: Left on left, Right on right, Anterior at top!)
        m = np.ones(len(xyz_pts), dtype=bool)
        u, v, depth = xyz_pts[:, 0], xyz_pts[:, 1], xyz_pts[:, 2]
        cu, cv = ch_pts[:, 0], ch_pts[:, 1]
        cq = ch_q
        ax.set_xlim(-78, 78)
        ax.set_ylim(-108, 78)
        ax.set_title("Dorsal (L | R)", fontsize=8.5, pad=3)

    # Depth-sort back to front for clean 3D occlusion & subtle depth shading
    order = np.argsort(depth)
    u, v, depth = u[order], v[order], depth[order]
    val_s = val_pts[m][order]
    cov_s = cov_pts[m][order]

    # Subtle 3D cortical shading based on normalized depth
    d_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-9)
    shade = 0.58 + 0.42 * d_norm

    cmap = cm.get_cmap(cmap_name)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    rgba = cmap(norm(val_s))
    # Blend uncovered cortex smoothly to anatomical light grey
    base_grey = np.array([0.84, 0.85, 0.87])
    alpha_cov = np.clip((cov_s - 0.18) / 0.55, 0.0, 1.0)[:, None]
    rgb = (alpha_cov * rgba[:, :3] + (1.0 - alpha_cov) * base_grey) * shade[:, None]
    rgb = np.clip(rgb, 0.0, 1.0)

    ax.scatter(u, v, c=rgb, s=2.2, marker="s", linewidths=0, rasterized=True)
    # Plot channel markers (small dots; bold white-rimmed stars for FDR q<0.05)
    ax.scatter(cu, cv, s=14, c="black", alpha=0.45, edgecolors="white", linewidths=0.4, zorder=5)
    sig = cq < 0.05
    if sig.any():
        ax.scatter(cu[sig], cv[sig], s=55, c="#FFD700", edgecolors="black", linewidths=0.9, marker="*", zorder=6)

    ax.set_aspect("equal")
    ax.axis("off")

fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8), gridspec_kw={"wspace": 0.04, "hspace": 0.18})

v_3way, c_3way = project_to_cortex(t_3way)
v_turn, c_turn = project_to_cortex(t_turn)

for col_i, vw in enumerate(["left", "dorsal", "right"]):
    render_cortex_view(axes[0, col_i], xyz, v_3way, c_3way, ch_xyz_cort, q_3way, vw, -2.8, 2.8)
    render_cortex_view(axes[1, col_i], xyz, v_turn, c_turn, ch_xyz_cort, q_turn, vw, -turn_limit, turn_limit)

axes[0, 0].text(-0.10, 1.04, "a", transform=axes[0, 0].transAxes, fontsize=12, fontweight="bold", va="top", ha="left")
axes[0, 0].text(-0.08, 0.5, "3-Way Interaction\n(TDDR+CBSI, n=37)", transform=axes[0, 0].transAxes,
                fontsize=9.0, fontweight="bold", va="center", ha="right", rotation=90)
axes[1, 0].text(-0.10, 1.04, "b", transform=axes[1, 0].transAxes, fontsize=12, fontweight="bold", va="top", ha="left")
axes[1, 0].text(-0.08, 0.5, f"180° Turning − Walk\n(GLM, {n_sig}/47 FDR)", transform=axes[1, 0].transAxes,
                fontsize=9.0, fontweight="bold", va="center", ha="right", rotation=90)

# Colorbars
for row_i, (vmin, vmax, lbl) in enumerate([(-2.8, 2.8, "3-Way t-stat"), (-turn_limit, turn_limit, "Turn − Walk t-stat")]):
    sm = cm.ScalarMappable(cmap="RdBu_r", norm=colors.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes[row_i, :].tolist(), fraction=0.018, pad=0.02, shrink=0.78)
    cb.set_label(lbl, fontsize=8)
    cb.ax.tick_params(labelsize=7.5)

fig.suptitle(f"MNI152 Cortical Projection (Row b Gold Stars: {n_sig}/47 ch FDR q < 0.05)",
             fontsize=10.5, fontweight="bold", y=0.98)
fig.savefig(PKG_FIG / "FigS4_3D_Cortical_Projection_MNI.png")
plt.close(fig)
print(f"FigS4: {n_sig}/47 turning channels")
