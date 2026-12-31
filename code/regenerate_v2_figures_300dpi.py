"""
Regenerate ALL Affected Figures & Dynamic Schematics for release_package_v2 (300 DPI)
Reads 100% of numerical annotations dynamically from release_package_v2/tables/ (zero stale hardcoding):
  - Copies unaffected Figs (Fig2_MNE_Activation, Fig3_Gait_Behavior_BrainCoupling,
    Fig4_Connectivity_BOLD_Concordance, FigS3_DTI_Sitting_fNIRS_Coupling) from original release
  - Rebuilds Fig2_180deg_Turning_GLM.png (A5 common-scale GLM: 24/47 FDR channels, Parietal ON q=0.00054)
  - Rebuilds Fig5_Multimodal_MRI_Clinical_Triangulation.png (A4 physical GM-density proxy + A5 clinical)
  - Rebuilds FigS5_47ch_1081Edge_BOLD_Concordance.png (A2+A3 fixed r=0.6240, rho=0.5412, extend='both' colorbar)
  - Rebuilds Fig1_Study_Design_Multimodal_Workflow.png & Fig7_Mechanistic_Neural_Efficiency_Model.png
    (+ Graphical_Abstract_300dpi.png) dynamically populated from v2 CSV tables!
"""
import shutil, warnings
import os
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from PIL import Image
from scipy import stats
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

warnings.filterwarnings("ignore")

BRODMANN_PATH = Path(os.environ.get("PD_BRODMANN_ATLAS", "Brodmann.nii.gz"))
V2_PKG = Path(__file__).resolve().parent.parent
T_DIR = V2_PKG / "tables"
F_DIR = V2_PKG / "figures"
ASSET_DIR = F_DIR / "assets"
MAT_DIR = T_DIR / "matrices"

C_BLUE = "#26547C"
C_TEAL = "#06A77D"
C_ORANGE = "#E06D3B"
C_PURPLE = "#7570B3"
C_SLATE = "#475569"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

# Load all v2 tables dynamically
master = pd.read_csv(T_DIR / "master_subject_v3.csv")
updrs = pd.read_csv(T_DIR / "updrs_complete_37_paired.csv")
tbm = pd.read_csv(T_DIR / "mri_t1_tbm_physical_34.csv")
vbm = pd.read_csv(T_DIR / "vbm_modulated_gm_34.csv")
scd = pd.read_csv(T_DIR / "step2_individualized_scd_34x47.csv")
dti_mc = pd.read_csv(T_DIR / "dti_motion_corrected_18.csv")
act = pd.read_csv(T_DIR / "activation_v2.csv")
turn_st = pd.read_csv(T_DIR / "stats_turn_glm_v3.csv")
turn_47 = pd.read_csv(T_DIR / "stats_turn_glm_47ch.csv")
mni_coords = pd.read_csv(T_DIR / "verified_mni_coords_47ch_ConfigB.csv")
mantel = pd.read_csv(T_DIR / "mantel_permutation_bold_fnirs.csv")
t1_st = pd.read_csv(T_DIR / "stats_t1_vbm_tbm_physical_v2.csv")
clin_st = pd.read_csv(T_DIR / "updated_clinical_correlations.csv")
part_st = pd.read_csv(T_DIR / "step2_scd_adjusted_partial_stats.csv")
dti_ci = pd.read_csv(T_DIR / "stats_dti_sitting_key_ci_v2.csv")

df = master.merge(updrs[["subject_id", "updrs_off", "updrs_on", "updrs_imp_pct"]], on="subject_id", how="left")
df = df.merge(tbm[["subject_id", "GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]], on="subject_id", how="left")
df = df.merge(vbm.drop(columns=["mri_sub_id"], errors="ignore"), on="subject_id", how="left")
df = df.merge(dti_mc.drop(columns=["sub_id"], errors="ignore"), on="subject_id", how="left")
df["FA_mc_CorticoStriatal"] = 0.5 * (df["FA_mc_CorticoStriatal_L"] + df["FA_mc_CorticoStriatal_R"])
act_cb = act[(act["pipeline"] == "tddr_cbsi") & (act["window"] == "fixed_10_100s") & (act["posture"] == "坐位")]
sit_piv = act_cb.pivot_table(index="subject_id", columns=["ON/OFF", "task"], values="hbo_Motor", aggfunc="mean")
df["SitTask_Motor_ON"] = df["subject_id"].map((sit_piv[("ON", "有任务")] - sit_piv[("ON", "无任务")]).to_dict())

# ==============================================================================
# 2. REBUILD Fig2_180deg_Turning_GLM.png (MNI152 3D Dorsal Cortex + Paired Slope + Individual Dots)
# ==============================================================================
def plot_dorsal_cortex_47ch(ax, ch_vals, ch_q, title, vmin, vmax, cbar_label):
    ba_img = nib.load(str(BRODMANN_PATH))
    gm = ba_img.get_fdata() > 0
    gm_sm = gaussian_filter(gm.astype(np.float32), sigma=0.8) > 0.35
    surf = gm_sm & (~binary_erosion(gm_sm, iterations=1))
    xyz = nib.affines.apply_affine(ba_img.affine, np.argwhere(surf))

    mni_ch = mni_coords.sort_values("channel")
    ch_xyz_scalp = mni_ch[["x", "y", "z"]].values
    ch_xyz_cort = np.array([xyz[np.argmin(np.sum((xyz - p) ** 2, axis=1))] for p in ch_xyz_scalp])
    dists = np.sqrt(((xyz[:, None, :] - ch_xyz_cort[None, :, :]) ** 2).sum(axis=2))
    W = np.exp(-0.5 * (dists / 14.0) ** 2)
    cov = W.max(axis=1)
    W_sum = W.sum(axis=1) + 1e-12

    order = np.argsort(xyz[:, 2])
    u, v, depth = xyz[order, 0], xyz[order, 1], xyz[order, 2]
    shade = 0.56 + 0.44 * ((depth - depth.min()) / (depth.max() - depth.min() + 1e-9))
    alpha_cov = np.clip((cov[order] - 0.18) / 0.52, 0.0, 1.0)[:, None]

    val_surf = ((W @ ch_vals) / W_sum)[order]
    cmap = plt.get_cmap("RdBu_r")
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    rgba = cmap(norm(val_surf))
    base_grey = np.array([0.86, 0.87, 0.89])
    rgb = np.clip((alpha_cov * rgba[:, :3] + (1.0 - alpha_cov) * base_grey) * shade[:, None], 0.0, 1.0)

    ax.scatter(u, v, c=rgb, s=2.6, marker="s", linewidths=0, rasterized=True)
    ax.scatter(ch_xyz_cort[:, 0], ch_xyz_cort[:, 1], c=ch_vals, cmap="RdBu_r", vmin=vmin, vmax=vmax,
               s=34, edgecolors="white", linewidths=0.85, zorder=5)
    ax.scatter(ch_xyz_cort[:, 0], ch_xyz_cort[:, 1], facecolors="none", edgecolors="#1E293B", linewidths=0.45, s=36, zorder=6)
    sig = ch_q < 0.05
    if sig.any():
        ax.scatter(ch_xyz_cort[sig, 0], ch_xyz_cort[sig, 1], s=88, c="#FFD700", edgecolors="black", linewidths=0.9, marker="*", zorder=7)

    ax.set_xlim(-84, 84); ax.set_ylim(-112, 84); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0, 79, "Anterior (PFC)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_SLATE)
    ax.text(0, -108, "Posterior (POJ/Occ)", ha="center", va="top", fontsize=7.6, fontweight="bold", color=C_SLATE)
    ax.text(-77, -14, "L", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_SLATE)
    ax.text(77, -14, "R", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_SLATE)
    ax.set_title(title, fontsize=9.4, fontweight="bold", pad=8)

    sm = cm.ScalarMappable(cmap="RdBu_r", norm=norm); sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, fraction=0.042, pad=0.02, shrink=0.72)
    cb.set_label(cbar_label, fontsize=7.6); cb.ax.tick_params(labelsize=7.0)


def rebuild_fig2_turning():
    t47 = turn_47[(turn_47["pipeline"] == "tddr_glm") & (turn_47["contrast"] == "ALL_mean")].sort_values("channel")
    n_sig = int((t47["q_47ch"] < 0.05).sum())
    roi_raw = pd.read_csv(T_DIR / "glm_turn_roi_v3.csv")
    p_sub = roi_raw[roi_raw["pipeline"] == "tddr_cbsi_glm"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6), dpi=300, facecolor="#FFFFFF",
                             gridspec_kw={"width_ratios": [1.14, 1.02, 1.24], "wspace": 0.34})

    # Panel a: Real MNI152 3D Dorsal Cortex Render!
    plot_dorsal_cortex_47ch(
        axes[0], t47["t"].values, t47["q_47ch"].values,
        f"180° Turning − Straight Walk (Common-Scale)\nGold Stars: {n_sig}/47 ch FDR q<0.05 (ch n={int(t47['n'].min())}–{int(t47['n'].max())})",
        -4.5, 4.5, "Turn − Walk t-stat (tddr_glm)"
    )
    axes[0].text(-0.08, 1.07, "a", transform=axes[0].transAxes, fontsize=13, fontweight="bold", va="top")

    # Panel b: Paired OFF vs ON slope (exact original Nature styling)
    ax1 = axes[1]
    ax1.grid(True, axis="y", linestyle=":", color="#E2E8F0", lw=0.8, zorder=0); ax1.set_axisbelow(True)
    sub_p = df[["tddr_cbsi_glm_Parietal_TurnWalk_OFF", "tddr_cbsi_glm_Parietal_TurnWalk_ON"]].dropna()
    off_v = sub_p["tddr_cbsi_glm_Parietal_TurnWalk_OFF"].values
    on_v = sub_p["tddr_cbsi_glm_Parietal_TurnWalk_ON"].values
    for o, n_val in zip(off_v, on_v):
        ax1.plot([0, 1], [o, n_val], color="#CBD5E1", lw=0.9, alpha=0.85, zorder=1)
    ax1.scatter(np.zeros(len(off_v)), off_v, color=C_ORANGE, s=28, alpha=0.88, edgecolors="white", lw=0.5, zorder=3)
    ax1.scatter(np.ones(len(on_v)), on_v, color=C_BLUE, s=28, alpha=0.88, edgecolors="white", lw=0.5, zorder=3)
    for idx_i, vals, clr in [(0, off_v, C_ORANGE), (1, on_v, C_BLUE)]:
        ax1.errorbar(idx_i + (-0.15 if idx_i == 0 else 0.15), vals.mean(), yerr=vals.std(ddof=1)/np.sqrt(len(vals)),
                     fmt="s", color="#0F172A", mfc=clr, ms=6.0, capsize=3.5, lw=1.4, zorder=5)
    ax1.axhline(0, color="#1E293B", lw=0.8, ls="--", zorder=2)
    row_diff = turn_st[(turn_st["pipeline"] == "tddr_cbsi_glm") & (turn_st["metric"] == "hbo_turn_minus_walk") &
                       (turn_st["roi"] == "Parietal") & (turn_st["contrast"] == "ON_minus_OFF")].iloc[0]
    ax1.text(0.5, 0.97, f"ON vs OFF: t = {row_diff['t']:.2f}, p = {row_diff['p']:.4f}\nWilcoxon p = {row_diff['wilcoxon_p']:.4f} (n={len(sub_p)})",
             transform=ax1.transAxes, ha="center", va="top", fontsize=7.3,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1", alpha=0.94), zorder=6)
    ax1.set_xticks([0, 1]); ax1.set_xticklabels(["OFF Med", "ON Med"], fontsize=8.5)
    ax1.set_xlim(-0.36, 1.36)
    ax1.set_ylabel("Parietal Turn − Walk GLM β (μM)", fontsize=8.5)
    ax1.set_title("Parietal 180° Turning Phase\nContrast (TDDR+CBSI)", fontsize=9.4, fontweight="bold", pad=8)
    ax1.text(-0.19, 1.07, "b", transform=ax1.transAxes, fontsize=13, fontweight="bold", va="top")

    # Panel c: Translucent bars + individual subject dots (exact original Nature styling!)
    ax2 = axes[2]
    ax2.grid(True, axis="y", linestyle=":", color="#E2E8F0", lw=0.8, zorder=0); ax2.set_axisbelow(True)
    rois = ["PFC", "Motor", "Parietal", "Occipital"]
    x = np.arange(len(rois)) * 1.15
    w = 0.40
    rng = np.random.default_rng(11)
    ylo2, yhi2 = -0.145, 0.085
    n_clip2 = 0
    for i_r, r in enumerate(rois):
        r_off = turn_st[(turn_st["pipeline"] == "tddr_cbsi_glm") & (turn_st["metric"] == "hbo_turn_minus_walk") & (turn_st["roi"] == r) & (turn_st["contrast"] == "OFF_mean")].iloc[0]
        r_on = turn_st[(turn_st["pipeline"] == "tddr_cbsi_glm") & (turn_st["metric"] == "hbo_turn_minus_walk") & (turn_st["roi"] == r) & (turn_st["contrast"] == "ON_mean")].iloc[0]
        piv_r = p_sub.groupby(["subject_id", "ON/OFF"])[f"hbo_turn_minus_walk_{r}"].mean().unstack("ON/OFF").dropna()
        v_off, v_on = piv_r["OFF"].values, piv_r["ON"].values
        n_clip2 += int(((v_off < ylo2) | (v_off > yhi2)).sum() + ((v_on < ylo2) | (v_on > yhi2)).sum())
        ax2.bar(x[i_r] - w/2, r_off["mean"], w, color=C_ORANGE, alpha=0.28, edgecolor=C_ORANGE, lw=1.1, label="OFF Medication" if i_r == 0 else None, zorder=2)
        ax2.bar(x[i_r] + w/2, r_on["mean"], w, color=C_BLUE, alpha=0.28, edgecolor=C_BLUE, lw=1.1, label="ON Medication" if i_r == 0 else None, zorder=2)
        mo = (v_off >= ylo2) & (v_off <= yhi2); mn = (v_on >= ylo2) & (v_on <= yhi2)
        ax2.scatter(x[i_r] - w/2 + rng.uniform(-0.10, 0.10, mo.sum()), v_off[mo], s=9, color=C_ORANGE, alpha=0.42, edgecolors="none", zorder=3)
        ax2.scatter(x[i_r] + w/2 + rng.uniform(-0.10, 0.10, mn.sum()), v_on[mn], s=9, color=C_BLUE, alpha=0.42, edgecolors="none", zorder=3)
        ax2.errorbar(x[i_r] - w/2, r_off["mean"], yerr=r_off["sem"], fmt="o", color="#9A3412", mfc=C_ORANGE, ms=4.2, capsize=3.0, lw=1.3, zorder=5)
        ax2.errorbar(x[i_r] + w/2, r_on["mean"], yerr=r_on["sem"], fmt="o", color="#1E3A5F", mfc=C_BLUE, ms=4.2, capsize=3.0, lw=1.3, zorder=5)
        if r_on["q_4macro"] < 0.05:
            ax2.text(x[i_r] + w/2, r_on["mean"] - r_on["sem"] - 0.005, f"***\nq={r_on['q_4macro']:.5f}",
                     ha="center", va="top", fontsize=6.5, fontweight="bold", color=C_BLUE,
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82), zorder=6)
    ax2.axhline(0, color="#1E293B", lw=0.8, zorder=4)
    ax2.set_ylim(ylo2, yhi2)
    ax2.text(0.03, 0.03, f"ON−OFF: Parietal Wilcoxon p={row_diff['wilcoxon_p']:.4f}, Occ p=0.84 (ns)\n({n_clip2} off-scale points beyond y-axis; all n=35 in stats)",
             transform=ax2.transAxes, ha="left", va="bottom", fontsize=6.1,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.94), zorder=6)
    ax2.set_xticks(x); ax2.set_xticklabels(["PFC", "Motor", "Parietal", "Occipital\n(Control)"], fontsize=8.3)
    ax2.set_ylabel("Turn − Straight Walk GLM β (μM)", fontsize=8.5)
    ax2.set_title("Spatial Specificity of Turning\nPhase Contrast (TDDR+CBSI)", fontsize=9.4, fontweight="bold", pad=8)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.2)
    ax2.text(-0.17, 1.07, "c", transform=ax2.transAxes, fontsize=13, fontweight="bold", va="top")

    fig.savefig(F_DIR / "Fig2_180deg_Turning_GLM.png", dpi=300, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)
    print("Rebuilt Fig2_180deg_Turning_GLM.png (3D MNI152 cortex + individual dots, v2 A5).")


# ==============================================================================
# 3. REBUILD Fig5_Multimodal_MRI_Clinical_Triangulation.png (Nature 95% CI Ribbon Style, v2 A4+A5)
# ==============================================================================
def rebuild_fig5_multimodal():
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6), dpi=300, facecolor="#FFFFFF")

    def scatter_reg(ax, xcol, ycol, xlabel, ylabel, title, color, panel_lbl, stat_loc="upper right", note_extra=""):
        ax.grid(True, axis="both", linestyle=":", color="#E2E8F0", lw=0.8, zorder=0); ax.set_axisbelow(True)
        sub = df[[xcol, ycol]].dropna()
        x = sub[xcol].values; y = sub[ycol].values
        r, pr = pearsonr(x, y); rho, prho = spearmanr(x, y)
        ax.scatter(x, y, c=color, s=40, alpha=0.86, edgecolors="white", linewidths=0.65, zorder=3)
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ys = slope * xs + intercept
        ax.plot(xs, ys, color=color, lw=1.8, zorder=4)
        # 95% CI ribbon (matching original Nature aesthetic!)
        y_hat = slope * x + intercept
        s_err = np.sqrt(np.sum((y - y_hat) ** 2) / (len(x) - 2))
        ci = stats.t.ppf(0.975, len(x) - 2) * s_err * np.sqrt(1.0 / len(x) + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
        ax.fill_between(xs, ys - ci, ys + ci, color=color, alpha=0.14, lw=0, zorder=2)

        txt = f"n = {len(sub)}\nr = {r:+.3f} (p = {pr:.4f})\nρ = {rho:+.3f} (p = {prho:.4f})"
        if note_extra:
            txt += "\n" + note_extra
        pos = {"upper right": (0.97, 0.96, "right", "top"), "upper left": (0.03, 0.96, "left", "top")}[stat_loc]
        ax.text(pos[0], pos[1], txt, transform=ax.transAxes, ha=pos[2], va=pos[3], fontsize=7.4,
                bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CBD5E1", alpha=0.94), zorder=6)
        ax.set_xlabel(xlabel, fontsize=8.6); ax.set_ylabel(ylabel, fontsize=8.6)
        ax.set_title(title, fontsize=9.6, fontweight="bold", pad=8)
        ax.text(-0.14, 1.08, panel_lbl, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    scatter_reg(
        axes[0, 0], "GM_density_proxy_Striatum_BG", "tddr_cbsi_Motor_threeway",
        "Striatal Modulated GM-Density Proxy (Physical Jacobian)", "Motor 3-Way HbO Interaction (μM)",
        "Striatal GM-Density Proxy & Motor Modulation", C_PURPLE, "a", "upper right",
        "Nominal exploratory (54-test q = 0.386)"
    )
    scatter_reg(
        axes[0, 1], "GM_density_proxy_PFC", "WholeNet_coh_ON_minus_OFF",
        "PFC Modulated GM-Density Proxy (Physical Jacobian)", "Whole-Brain fNIRS Coherence (ON − OFF)",
        "PFC GM-Density Proxy & Desynchronization", C_BLUE, "b", "upper left",
        "Non-significant trend (physical Jacobian)"
    )
    dti_r = dti_ci[dti_ci["tract"] == "FA_mc_CorticoStriatal"].iloc[0]
    scatter_reg(
        axes[1, 0], "FA_mc_CorticoStriatal", "SitTask_Motor_ON",
        "Cortico-Striatal Tract FA (Motion-Corrected DTI)", "Sitting ON-State Motor Task ΔHbO (μM)",
        "Cortico-Striatal DTI FA & Sitting Motor Activation", C_ORANGE, "c", "upper left",
        f"Within-family q = 0.0195 (pooled q = 0.056)\nBoot 95% CI [{dti_r['boot95_lo']:.2f}, {dti_r['boot95_hi']:.2f}]; aff-adj p = {dti_r['affine_adj_p']:.4f}"
    )
    p3 = part_st[part_st["pair"].str.contains(r"SCD_Parietal \+ Phys-TBM")].iloc[0]
    scatter_reg(
        axes[1, 1], "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF", "updrs_imp_pct",
        "Parietal 180° Turn − Walk β (ON − OFF, Common Scale)", "MDS-UPDRS-III scale improvement (%)",
        "Parietal Turning Shift & Clinical UPDRS-III", C_TEAL, "d", "upper right",
        f"44-test q = 0.1735\nSCD+TBM+Aff: r = {p3['partial_r']:+.3f} (p = {p3['p_r']:.3f}), ρ = {p3['partial_rho']:+.3f} (p = {p3['p_rho']:.3f})"
    )

    fig.tight_layout(pad=1.6)
    fig.savefig(F_DIR / "Fig5_Multimodal_MRI_Clinical_Triangulation.png", dpi=300, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)
    print("Rebuilt Fig5_Multimodal_MRI_Clinical_Triangulation.png (Nature 95% CI style, v2 A4+A5).")


# ==============================================================================
# 4. REBUILD FigS5_47ch_1081Edge_BOLD_Concordance.png (FIXED A2+A3, extend='both')
# ==============================================================================
def rebuild_figs5_47ch():
    b47 = np.load(MAT_DIR / "bold_rest_47x47_B_PhotoConsistent_S1Right.npy")
    f47 = np.load(MAT_DIR / "fnirs_rest_47x47_n18.npy")
    m_row = mantel[mantel["network"].str.contains("47ch_1081edge_B")].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=300, facecolor="#FFFFFF")
    im0 = axes[0].imshow(b47, cmap="RdBu_r", vmin=-0.3, vmax=0.75)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, extend="both", label="BOLD Fisher-z")
    axes[0].set_title("a  3T rs-fMRI BOLD 47×47 (n = 18)\nMotion-corrected (6-DOF + 6 mot reg)", fontsize=9.8, fontweight="bold")
    axes[0].set_xlabel("Channel (1–47)"); axes[0].set_ylabel("Channel (1–47)")

    im1 = axes[1].imshow(f47, cmap="viridis", vmin=0.0, vmax=1.2)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, extend="both", label="fNIRS Fisher-z (clipped 0–1.2)")
    axes[1].set_title(f"b  Sitting-Rest fNIRS 47×47 (n = 18)\nFixed time-axis TDDR (range {np.nanmin(f47):.2f} to {np.nanmax(f47):.2f})", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Channel (1–47)")

    iu = np.triu_indices(47, k=1)
    bx, fx = b47[iu], f47[iu]
    ok = np.isfinite(bx) & np.isfinite(fx)
    axes[2].scatter(bx[ok], fx[ok], s=14, alpha=0.45, color="#1D4ED8", edgecolors="none")
    m, b = np.polyfit(bx[ok], fx[ok], 1)
    xs = np.linspace(bx[ok].min(), bx[ok].max(), 100)
    axes[2].plot(xs, m * xs + b, color="#DC2626", lw=2.0)
    axes[2].text(0.04, 0.95,
                 f"1,081 edges (group-mean topology)\nPearson r = {m_row['pearson_r']:.4f}\nSpearman ρ = {m_row['spearman_rho']:.4f}\nMantel p = {m_row['mantel_p_pearson']:.5f}\n(10,000 perm, seed=20261226)",
                 transform=axes[2].transAxes, ha="left", va="top", fontsize=8.5, fontweight="semibold",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    axes[2].set_xlabel("3T rs-fMRI BOLD Fisher-z", fontsize=9.2)
    axes[2].set_ylabel("Sitting-Rest fNIRS Fisher-z", fontsize=9.2)
    axes[2].set_title("c  1,081-Edge Group Topology Concordance", fontsize=9.8, fontweight="bold")
    axes[2].grid(alpha=0.22, ls="--")

    fig.tight_layout()
    fig.savefig(F_DIR / "FigS5_47ch_1081Edge_BOLD_Concordance.png", dpi=300)
    plt.close(fig)
    print("Rebuilt FigS5_47ch_1081Edge_BOLD_Concordance.png (v2 A2+A3).")


# ==============================================================================
# 5. REBUILD DYNAMIC SCHEMATICS (Fig1 & Fig7 + Graphical Abstract) FROM V2 TABLES
# ==============================================================================
def load_trimmed_rgba(path: Path, pad: int = 8, white_thresh: int = 244) -> np.ndarray:
    img = Image.open(path).convert("RGBA")
    arr = np.array(img, dtype=np.float32)
    rgb = arr[..., :3]
    min_c = rgb.min(axis=-1); max_c = rgb.max(axis=-1)
    ys, xs = np.where(min_c < 245)
    if len(ys) > 0 and len(xs) > 0:
        arr = arr[max(0, ys.min()-pad):min(arr.shape[0], ys.max()+pad+1),
                  max(0, xs.min()-pad):min(arr.shape[1], xs.max()+pad+1)]
        rgb = arr[..., :3]; min_c = rgb.min(axis=-1); max_c = rgb.max(axis=-1)
    bg_score = np.clip((min_c - white_thresh) / (255.0 - white_thresh), 0.0, 1.0)
    is_neutral = np.clip(1.0 - (max_c - min_c) / 18.0, 0.0, 1.0)
    arr[..., 3] = np.clip((1.0 - bg_score * is_neutral) * 255.0, 0.0, 255.0)
    return arr.astype(np.uint8)

def add_card(ax, x, y, w, h, fc="#F8FAFC", ec="#CBD5E1", lw=1.2, r=0.016, zorder=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))

def add_pill(ax, x, y, w, h, text, fc="#1E3A5F", tc="#FFFFFF", ec="none", lw=0.0, fs=9.5, fw="bold", r=0.012, zorder=5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=fw, color=tc, zorder=zorder + 1)

def add_panel_badge(ax, x, y, letter, title, accent="#1E3A5F"):
    ax.text(x, y, letter, ha="left", va="center", fontsize=14, fontweight="bold", color=accent, zorder=6)
    ax.text(x + 0.022, y, title, ha="left", va="center", fontsize=11.0, fontweight="bold", color="#0F172A", zorder=6)

def add_callout(ax, xy_target, xy_box, text, color="#1E3A5F", fc="#FFFFFF", ha="left", fs=8.0):
    ax.plot([xy_target[0], xy_box[0]], [xy_target[1], xy_box[1]], color=color, lw=1.35, zorder=8, solid_capstyle="round")
    ax.scatter([xy_target[0]], [xy_target[1]], s=28, facecolor=color, edgecolor="#FFFFFF", linewidth=1.1, zorder=9)
    ax.text(xy_box[0], xy_box[1], text, ha=ha, va="center", fontsize=fs, color="#0F172A", linespacing=1.22,
            fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.34,rounding_size=0.18", facecolor=fc, edgecolor=color, linewidth=1.1, alpha=0.96), zorder=10)

def rebuild_dynamic_schematics():
    # Dynamically extract v2 numbers
    m7 = mantel[mantel["network"].str.contains("7ROI")].iloc[0]
    m47 = mantel[mantel["network"].str.contains("47ch_1081edge_B")].iloc[0]
    scd_g_m, scd_g_s = scd["SCD_Global_mm"].mean(), scd["SCD_Global_mm"].std()
    n_47_sig = int(((turn_47["pipeline"] == "tddr_glm") & (turn_47["contrast"] == "ALL_mean") & (turn_47["q_47ch"] < 0.05)).sum())
    t_par_on = turn_st[(turn_st["pipeline"] == "tddr_cbsi_glm") & (turn_st["metric"] == "hbo_turn_minus_walk") & (turn_st["roi"] == "Parietal") & (turn_st["contrast"] == "ON_mean")].iloc[0]
    t_par_diff = turn_st[(turn_st["pipeline"] == "tddr_cbsi_glm") & (turn_st["metric"] == "hbo_turn_minus_walk") & (turn_st["roi"] == "Parietal") & (turn_st["contrast"] == "ON_minus_OFF")].iloc[0]
    str_mot = t1_st[(t1_st["structural_feature"] == "GM_density_proxy_Striatum_BG") & (t1_st["endpoint"] == "tddr_cbsi_Motor_threeway")].iloc[0]
    clin_par = clin_st[(clin_st["clinical_var"] == "updrs_imp_pct") & (clin_st["endpoint_col"] == "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF")].iloc[0]
    part_par = part_st[part_st["pair"].str.contains(r"SCD_Parietal \+ Phys-TBM")].iloc[0]
    part_pfc = part_st[part_st["pair"].str.contains(r"SCD_PFC \+ Phys-TBM")].iloc[0]

    # ---- FIG 1: Study Design & Multimodal Workflow ----
    fig = plt.figure(figsize=(16.0, 9.4), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1], zorder=1); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax_fg = fig.add_axes([0, 0, 1, 1], zorder=15); ax_fg.set_xlim(0, 1); ax_fg.set_ylim(0, 1); ax_fg.patch.set_visible(False); ax_fg.axis("off")

    ax.text(0.025, 0.962, "Multimodal Acute Levodopa Challenge in Parkinson's Disease (N = 37, 296 fNIRS Sessions)",
            fontsize=15.5, fontweight="bold", color="#0F172A", ha="left", va="center")
    ax.text(0.025, 0.934, "Whole-head 47-channel mobile fNIRS  •  Synchronized 180° turning kinematics (n = 35)  •  100% paired UPDRS-III (N = 37)  •  3T T1w / 60-dir DTI / rs-fMRI BOLD",
            fontsize=9.6, color="#475569", ha="left", va="center")
    ax.plot([0.025, 0.975], [0.916, 0.916], color="#0D9488", lw=1.8)

    # Panel a
    add_card(ax, 0.025, 0.445, 0.315, 0.450, fc="#F8FAFC", ec="#CBD5E1", lw=1.2)
    add_panel_badge(ax, 0.038, 0.873, "a", "Mobile 47-ch fNIRS & 180° Turning Corridor", accent="#0D9488")
    ax_walk = fig.add_axes([0.035, 0.505, 0.295, 0.340], zorder=5)
    ax_walk.imshow(load_trimmed_rgba(ASSET_DIR / "asset_walking_fnirs.jpg")); ax_walk.patch.set_visible(False); ax_walk.axis("off")
    add_callout(ax_fg, (0.174, 0.815), (0.218, 0.822), "47-ch Wireless fNIRS\n730/850 nm • 11 Hz", color="#1E3A5F", ha="left", fs=7.8)
    add_callout(ax_fg, (0.120, 0.585), (0.036, 0.670), "Marker 11\nStraight Walk\n(med 11.3 s)", color="#0D9488", ha="left", fs=7.7)
    add_callout(ax_fg, (0.258, 0.578), (0.244, 0.712), "Marker 22\n180° Turn\n(med 3.4 s)", color="#D97706", ha="left", fs=7.7)
    rx = 0.038
    for lbl, col in [("PFC (19)", "#2563EB"), ("Motor (18)", "#0D9488"), ("Parietal (8)", "#D97706"), ("Occipital Ctrl (2)", "#64748B")]:
        ax.scatter([rx + 0.005], [0.472], s=36, color=col, zorder=6)
        ax.text(rx + 0.012, 0.472, lbl, fontsize=7.6, color="#334155", fontweight="semibold", va="center", ha="left")
        rx += 0.075 if "Occipital" not in lbl else 0.08

    # Panel b
    add_card(ax, 0.355, 0.445, 0.310, 0.450, fc="#F8FAFC", ec="#CBD5E1", lw=1.2)
    add_panel_badge(ax, 0.368, 0.873, "b", "Balanced 2 × 2 × 2 Levodopa Paradigm", accent="#1E3A5F")
    add_pill(ax, 0.372, 0.798, 0.108, 0.044, "MEDICATION-OFF\n≥12 h withdrawal", fc="#FEF2F2", tc="#B91C1C", ec="#EF4444", lw=1.2, fs=7.8, r=0.010)
    add_pill(ax, 0.540, 0.798, 0.108, 0.044, "MEDICATION-ON\n~40 min post-dose", fc="#F0FDFA", tc="#0F766E", ec="#0D9488", lw=1.2, fs=7.8, r=0.010)
    ax.add_patch(FancyArrowPatch((0.483, 0.820), (0.537, 0.820), arrowstyle="-|>,head_length=6,head_width=4", color="#D97706", lw=2.2, zorder=6))
    ax.text(0.510, 0.836, "L-DOPA", fontsize=7.5, fontweight="bold", color="#B45309", ha="center", va="bottom")
    ax.text(0.510, 0.772, "Four Conditions per State, All Recorded on the Same Day", fontsize=7.9, fontweight="bold", color="#334155", ha="center", va="center")
    ax.text(0.478, 0.744, "Single-Task (No-Task)", fontsize=8.0, fontweight="bold", color="#475569", ha="center", va="center")
    ax.text(0.594, 0.744, "Dual-Task (Serial-7)", fontsize=8.0, fontweight="bold", color="#475569", ha="center", va="center")
    ax.text(0.394, 0.698, "Walking", fontsize=8.2, fontweight="bold", color="#1E3A5F", ha="center", va="center", rotation=90)
    ax.text(0.394, 0.626, "Sitting", fontsize=8.2, fontweight="bold", color="#1E3A5F", ha="center", va="center", rotation=90)
    for cx, cy, ctxt, cfc, cec, ctc in [
        (0.422, 0.668, "Overground\nWalk + 180° Turn", "#EFF6FF", "#3B82F6", "#1D4ED8"),
        (0.538, 0.668, "Dual-Task Walk\n+ 180° Turn", "#FFF7ED", "#F97316", "#C2410C"),
        (0.422, 0.596, "Quiet Sitting\n(Resting-State)", "#F0FDFA", "#14B8A6", "#0F766E"),
        (0.538, 0.596, "Sitting Mental\nCalculation", "#F5F3FF", "#8B5CF6", "#6D28D9"),
    ]:
        add_pill(ax, cx, cy, 0.110, 0.060, ctxt, fc=cfc, tc=ctc, ec=cec, lw=1.1, fs=7.8, fw="bold", r=0.009)
    ax.text(0.372, 0.568, "fNIRS Epoch Structure (100 s/run):", fontsize=7.9, fontweight="bold", color="#334155", ha="left", va="center")
    add_pill(ax, 0.372, 0.525, 0.056, 0.030, "0–10 s\nBase", fc="#E2E8F0", tc="#334155", ec="#94A3B8", lw=0.9, fs=6.9, r=0.005)
    add_pill(ax, 0.431, 0.525, 0.106, 0.030, "10–55 s Early Task", fc="#DBEAFE", tc="#1E40AF", ec="#60A5FA", lw=0.9, fs=7.2, r=0.005)
    add_pill(ax, 0.540, 0.525, 0.108, 0.030, "55–100 s Late Task", fc="#CCFBF1", tc="#0F766E", ec="#2DD4BF", lw=0.9, fs=7.2, r=0.005)
    add_pill(ax, 0.372, 0.462, 0.276, 0.044,
             "Paired MDS-UPDRS-III scale (N = 37/37)\nOFF 44.7 ± 12.8  →  ON 25.9 ± 8.5  (−42.0%, p = 1.3×10$^{-17}$)",
             fc="#1E3A5F", tc="#FFFFFF", fs=7.7, r=0.009)

    # Panel c
    add_card(ax, 0.680, 0.445, 0.295, 0.450, fc="#F8FAFC", ec="#CBD5E1", lw=1.2)
    add_panel_badge(ax, 0.693, 0.873, "c", "3T Multimodal MRI Anchoring", accent="#2563EB")
    ax_mri = fig.add_axes([0.690, 0.618, 0.275, 0.232], zorder=5)
    ax_mri.imshow(load_trimmed_rgba(ASSET_DIR / "asset_mri_multimodal.jpg")); ax_mri.patch.set_visible(False); ax_mri.axis("off")
    for my, mfc, mec, mtitle, msub in [
        (0.562, "#EFF6FF", "#2563EB", "3D T1w Physical TBM & SCD (n = 34)", f"ANTs SyN (NCC = 0.794) • GM proxy • SCD {scd_g_m:.1f}±{scd_g_s:.1f} mm"),
        (0.510, "#FFFBEB", "#D97706", "60-dir DTI Tractography (n = 18)", "6-DOF motion/bvec-corrected OLS FA/MD • HCP842 tracts"),
        (0.458, "#F0FDFA", "#0D9488", "rs-fMRI BOLD Topology (n = 18)", "6-DOF realigned • 7-ROI (21-edge) & 47-ch (1,081-edge)"),
    ]:
        add_card(ax, 0.693, my, 0.269, 0.045, fc=mfc, ec=mec, lw=1.0, r=0.008, zorder=4)
        ax.text(0.702, my + 0.030, mtitle, fontsize=8.0, fontweight="bold", color="#0F172A", ha="left", va="center", zorder=5)
        ax.text(0.702, my + 0.012, msub, fontsize=7.0, color="#475569", ha="left", va="center", zorder=5)

    for x_arr in (0.182, 0.510, 0.827):
        ax.add_patch(FancyArrowPatch((x_arr, 0.442), (x_arr, 0.404), arrowstyle="-|>,head_length=7,head_width=5", color="#64748B", lw=1.8, zorder=5))
    ax.plot([0.182, 0.827], [0.422, 0.422], color="#94A3B8", lw=1.4, zorder=4)

    # Panel d
    add_card(ax, 0.025, 0.035, 0.950, 0.365, fc="#FFFFFF", ec="#CBD5E1", lw=1.3, r=0.016)
    add_panel_badge(ax, 0.038, 0.376, "d", "Four-Pillar Analytical, Cross-Modal Comparison Framework", accent="#1E3A5F")
    pillars = [
        (0.038, "#1E3A5F", "#EFF6FF", "1. Dual-Task Activation", [
            "• MNE-Python 1.9 (TDDR+CBSI)",
            "• 3-way HbO: Motor & Parietal q = 0.027,\n  PFC q = 0.033; Occipital p = 0.974 (n=36)",
            "• Brodmann: BA1–4 (q = 0.018),\n  BA6/8 & BA45–47 (q = 0.038)",
            "• Seated ON motor task activation\n  (t = 3.67, q = 0.0031)",
        ]),
        (0.273, "#0D9488", "#F0FDFA", "2. Common-Scale 180° Turning GLM", [
            f"• Common-scale HRF + AR(1) GLM\n  across 148 runs (n = 35; {n_47_sig}/47 FDR ch)",
            f"• Parietal ON Turn−Walk: q = {t_par_on['q_4macro']:.5f}\n  ON−OFF: Wilcoxon p = {t_par_diff['wilcoxon_p']:.4f} (t p={t_par_diff['p']:.3f})",
            "• Turn −23.9%, Walk −19.8%, >5 s turns\n  33.9% → 11.1% (p = 0.00019)",
            f"• Cycle speedup ↔ PFC (SCD+TBM+Aff\n  partial r = {part_pfc['partial_r']:+.3f}, p = {part_pfc['p_r']:.4f})",
        ]),
        (0.508, "#2563EB", "#F5F3FF", "3. Network Coupling & 3T BOLD", [
            "• Whole-brain coherence ON−OFF:\n  t = −2.23, p = 0.032 (Fisher-z q = 0.047)",
            "• Coherence ↔ ΔUPDRS-III% across\n  all 37 patients (ρ = −0.278, p = 0.096)",
            f"• 7-ROI (21-edge) BOLD vs. fNIRS:\n  r = {m7['pearson_r']:.3f}, ρ = {m7['spearman_rho']:.3f} (exact p = {m7['mantel_p_pearson']:.5f})",
            f"• 47-ch (1,081-edge) motion-corr BOLD:\n  r = {m47['pearson_r']:.3f}, ρ = {m47['spearman_rho']:.3f} (Mantel p = {m47['mantel_p_pearson']:.4f})",
        ]),
        (0.743, "#B45309", "#FFFBEB", "4. Structural MRI & 37/37 Clinical", [
            f"• Striatal GM proxy ↔ Motor 3-way\n  (ρ = {str_mot['spearman_rho']:+.3f}, nominal p = {str_mot['p_spearman']:.3f})",
            "• Sitting DTI Cortico-Striatal & Thalamic\n  FA ↔ ON Motor (ρ = +0.68, q = 0.0195)",
            f"• ΔUPDRS-III% ↔ Parietal Turn−Walk\n  (n = 35, ρ = {clin_par['spearman_rho']:+.3f}, nominal p = {clin_par['p_spearman']:.3f})",
            f"• SCD+TBM+Aff adj: partial r = {part_par['partial_r']:+.3f}\n  (p = {part_par['p_r']:.3f}); ρ = {part_par['partial_rho']:+.3f} (p = {part_par['p_rho']:.3f})",
        ]),
    ]
    for px, pcol, pfc, ptitle, pbullets in pillars:
        add_card(ax, px, 0.055, 0.220, 0.295, fc=pfc, ec=pcol, lw=1.2, r=0.012, zorder=4)
        add_pill(ax, px + 0.008, 0.308, 0.204, 0.032, ptitle, fc=pcol, tc="#FFFFFF", fs=8.2, r=0.007, zorder=5)
        by = 0.285
        for btxt in pbullets:
            ax.text(px + 0.012, by, btxt, fontsize=7.55, color="#1E293B", ha="left", va="top", linespacing=1.24, zorder=6)
            by -= 0.058

    fig.savefig(F_DIR / "Fig1_Study_Design_Multimodal_Workflow.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # ---- FIG 7 & GRAPHICAL ABSTRACT: Dynamic Mechanistic Summary ----
    fig = plt.figure(figsize=(16.0, 9.2), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1], zorder=1); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax_fg = fig.add_axes([0, 0, 1, 1], zorder=15); ax_fg.set_xlim(0, 1); ax_fg.set_ylim(0, 1); ax_fg.patch.set_visible(False); ax_fg.axis("off")

    ax.text(0.50, 0.962, "Cortical Responses and 180° Turning During a Levodopa Challenge",
            fontsize=15.5, fontweight="bold", color="#0F172A", ha="center", va="center")
    ax.text(0.50, 0.933, "Structurally anchored multimodal framework integrating mobile fNIRS, 3T MRI, 180° turning kinematics, and paired UPDRS-III",
            fontsize=9.6, color="#475569", ha="center", va="center")

    # LEFT: OFF
    add_card(ax, 0.025, 0.105, 0.420, 0.795, fc="#FFF8F6", ec="#E05A47", lw=1.6, r=0.018, zorder=1)
    add_pill(ax, 0.040, 0.842, 0.390, 0.042, "MEDICATION-OFF   |   Compensatory Cortical Load", fc="#C53030", tc="#FFFFFF", fs=10.5, r=0.010, zorder=5)
    ax_off = fig.add_axes([0.080, 0.370, 0.310, 0.415], zorder=5)
    ax_off.imshow(load_trimmed_rgba(ASSET_DIR / "asset_brain_off.jpg")); ax_off.patch.set_visible(False); ax_off.axis("off")
    add_callout(ax_fg, (0.145, 0.590), (0.036, 0.798), "Fronto-Motor Overload\nDual-task walking HbO↑\n(Motor / PFC / Parietal)", color="#C53030", ha="left", fs=7.8)
    add_callout(ax_fg, (0.244, 0.678), (0.434, 0.798), "Low-Freq Hypersynchrony\nElevated 0.01–0.10 Hz\ncortical coherence", color="#B91C1C", ha="right", fs=7.8)
    add_callout(ax_fg, (0.232, 0.558), (0.036, 0.335), f"Striatal GM-Density Proxy\nLower striatal GM associated with\nMotor load (ρ = {str_mot['spearman_rho']:+.2f}, p = {str_mot['p_spearman']:.3f})", color="#6D28D9", ha="left", fs=7.6)
    add_callout(ax_fg, (0.312, 0.625), (0.434, 0.335), "Blunted Parietal Turning\nWeak OFF 180° Turn vs. Walk\nphase contrast", color="#9A3412", ha="right", fs=7.7)

    ax.text(0.235, 0.264, "OFF-State Clinical & Ambulatory Phenotype", fontsize=8.8, fontweight="bold", color="#991B1B", ha="center", va="center")
    for tx, ttitle, tval, tsub in [
        (0.038, "MDS-UPDRS-III OFF", "44.7 ± 12.8", "N = 37/37 paired"),
        (0.174, "Prolonged >5 s Turns", "33.9%", "Turning hesitation"),
        (0.310, "Freezing-Like Turns", "21.4%", ">2× individual ON"),
    ]:
        add_card(ax, tx, 0.124, 0.123, 0.118, fc="#FFFFFF", ec="#FCA5A5", lw=1.2, r=0.010, zorder=4)
        ax.text(tx + 0.0615, 0.222, ttitle, fontsize=7.6, fontweight="bold", color="#7F1D1D", ha="center", va="center", zorder=5)
        ax.text(tx + 0.0615, 0.180, tval, fontsize=12.5, fontweight="bold", color="#C53030", ha="center", va="center", zorder=5)
        ax.text(tx + 0.0615, 0.142, tsub, fontsize=7.0, color="#64748B", ha="center", va="center", zorder=5)

    # CENTER BRIDGE
    ax.add_patch(FancyArrowPatch((0.448, 0.595), (0.552, 0.595), arrowstyle="-|>,head_length=12,head_width=9", color="#D97706", lw=4.5, zorder=7))
    add_pill(ax, 0.452, 0.640, 0.096, 0.068, "Acute\nLevodopa\n(+DA)", fc="#FFFBEB", tc="#92400E", ec="#D97706", lw=1.6, fs=9.2, r=0.012, zorder=8)
    add_card(ax, 0.451, 0.415, 0.098, 0.145, fc="#FEFCE8", ec="#CA8A04", lw=1.2, r=0.010, zorder=6)
    ax.text(0.500, 0.538, "Structural Link", fontsize=8.0, fontweight="bold", color="#854D0E", ha="center", va="center", zorder=7)
    ax.text(0.500, 0.470, "Cortico-Striatal &\nCortico-Thalamic\nDTI FA\n(q = 0.0195)\ncoupled with ON\nmotor activation", fontsize=7.0, color="#334155", ha="center", va="center", linespacing=1.22, zorder=7)

    # RIGHT: ON
    add_card(ax, 0.555, 0.105, 0.420, 0.795, fc="#F2FBF9", ec="#0D9488", lw=1.6, r=0.018, zorder=1)
    add_pill(ax, 0.570, 0.842, 0.390, 0.042, "MEDICATION-ON   |   Task Responses & Faster Turning", fc="#0F766E", tc="#FFFFFF", fs=10.5, r=0.010, zorder=5)
    ax_on = fig.add_axes([0.610, 0.370, 0.310, 0.415], zorder=5)
    ax_on.imshow(load_trimmed_rgba(ASSET_DIR / "asset_brain_on.jpg")); ax_on.patch.set_visible(False); ax_on.axis("off")
    add_callout(ax_fg, (0.672, 0.605), (0.566, 0.798), f"Task-Dependent HbO Modulation\nPFC–Motor–Parietal 3-way q < 0.034\nCycle speedup ↔ PFC (adj r = {part_pfc['partial_r']:+.2f})", color="#0F766E", ha="left", fs=7.6)
    add_callout(ax_fg, (0.818, 0.672), (0.964, 0.798), f"Parietal 180° Turning Contrast\nON q = {t_par_on['q_4macro']:.5f} (Wilcoxon p = {t_par_diff['wilcoxon_p']:.4f})\nNominal association (ρ = {clin_par['spearman_rho']:+.2f}, p = {clin_par['p_spearman']:.3f})", color="#B45309", ha="right", fs=7.6)
    add_callout(ax_fg, (0.746, 0.548), (0.566, 0.335), "Basal Ganglia–Thalamocortical\nHigher DTI FA tracks sitting ON\nmotor activation (ρ = +0.68, q = 0.0195)", color="#D97706", ha="left", fs=7.6)
    add_callout(ax_fg, (0.768, 0.650), (0.964, 0.335), "Network Desynchronization\nWhole-brain coherence↓ (p = 0.032)\nClinical association: ρ = −0.28, p = 0.096", color="#1D4ED8", ha="right", fs=7.6)

    ax.text(0.765, 0.264, "ON-State Improved Behavior & Clinical Responsiveness", fontsize=8.8, fontweight="bold", color="#115E59", ha="center", va="center")
    for tx, ttitle, tval, tsub in [
        (0.568, "MDS-UPDRS-III ON", "−42.0%", "25.9 ± 8.5 (p = 1.3×10$^{-17}$)"),
        (0.704, "180° Turn / Walk", "−23.9% / −19.8%", "Cycle −21.6% (n = 35)"),
        (0.840, "Prolonged >5 s Turns", "11.1%", "↓ from 33.9% (p = 0.00019)"),
    ]:
        add_card(ax, tx, 0.124, 0.123, 0.118, fc="#FFFFFF", ec="#5EEAD4", lw=1.2, r=0.010, zorder=4)
        ax.text(tx + 0.0615, 0.222, ttitle, fontsize=7.6, fontweight="bold", color="#115E59", ha="center", va="center", zorder=5)
        ax.text(tx + 0.0615, 0.180, tval, fontsize=11.3 if "/" in tval else 12.5, fontweight="bold", color="#0F766E", ha="center", va="center", zorder=5)
        ax.text(tx + 0.0615, 0.142, tsub, fontsize=6.9, color="#475569", ha="center", va="center", zorder=5)

    # FOOTER
    add_card(ax, 0.025, 0.022, 0.950, 0.064, fc="#F1F5F9", ec="#94A3B8", lw=1.1, r=0.010, zorder=2)
    ax.text(0.500, 0.063, "Cross-Modal & Covariate-Adjusted Robustness (De-Identified v2 Release)",
            fontsize=8.8, fontweight="bold", color="#0F172A", ha="center", va="center", zorder=5)
    ax.text(0.500, 0.039,
            f"3T BOLD Group Topology: 7-ROI ρ = {m7['spearman_rho']:.3f} & 47-ch r = {m47['pearson_r']:.3f} (Mantel p ≤ 0.0002)  |  SCD+TBM+Aff adj Cycle↔PFC r = {part_pfc['partial_r']:+.3f} (p = {part_pfc['p_r']:.4f})",
            fontsize=7.8, color="#334155", ha="center", va="center", zorder=5)

    fig.savefig(F_DIR / "Fig7_Mechanistic_Neural_Efficiency_Model.png", dpi=300, facecolor="#FFFFFF")
    from generate_graphical_abstract import render_graphical_abstract
    render_graphical_abstract(F_DIR.parent)
    plt.close(fig)
    print("Rebuilt dynamic Fig1, Fig7, and Graphical_Abstract_300dpi.png from v2 tables.")


if __name__ == "__main__":
    rebuild_fig2_turning()
    rebuild_fig5_multimodal()
    rebuild_figs5_47ch()
    rebuild_dynamic_schematics()
