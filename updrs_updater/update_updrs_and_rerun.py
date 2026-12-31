"""
Safe Non-Overwriting Clinical UPDRS-III Re-Evaluation Script (v2, De-Identified)
- Uses subject_id (PD01..PD37) exclusively (zero PII).
- Writes ONLY to --output-dir (default: updrs_updater/updated_outputs); NEVER overwrites frozen tables/.
- Computes exact partial correlation df = n - rank(X) - 1 (= n - 2 - k) with full-family BH-FDR.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests


def partial_stats(data, x, y, covs):
    sub = data[[x, y] + covs].dropna()
    n = len(sub)
    X = np.column_stack([np.ones(n)] + [sub[c].values.astype(float) for c in covs])
    rank = int(np.linalg.matrix_rank(X))
    df_dof = n - rank - 1
    rx = sub[x].values.astype(float) - X @ np.linalg.lstsq(X, sub[x].values.astype(float), rcond=None)[0]
    ry = sub[y].values.astype(float) - X @ np.linalg.lstsq(X, sub[y].values.astype(float), rcond=None)[0]
    r = float(np.corrcoef(rx, ry)[0, 1])
    pr = float(2.0 * stats.t.sf(abs(r * np.sqrt(df_dof / max(1e-12, 1.0 - r ** 2))), df_dof))

    Xr = np.column_stack([np.ones(n)] + [pd.Series(sub[c].values).rank().values for c in covs])
    rxr = pd.Series(sub[x].values).rank().values - Xr @ np.linalg.lstsq(Xr, pd.Series(sub[x].values).rank().values, rcond=None)[0]
    ryr = pd.Series(sub[y].values).rank().values - Xr @ np.linalg.lstsq(Xr, pd.Series(sub[y].values).rank().values, rcond=None)[0]
    rho = float(np.corrcoef(rxr, ryr)[0, 1])
    prho = float(2.0 * stats.t.sf(abs(rho * np.sqrt(df_dof / max(1e-12, 1.0 - rho ** 2))), df_dof))
    return n, df_dof, r, pr, rho, prho


def main():
    base = Path(__file__).resolve().parent
    pkg = base.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-dir", type=Path, default=pkg)
    ap.add_argument("--output-dir", type=Path, default=base / "updated_outputs")
    args = ap.parse_args()

    tdir = args.pkg_dir / "tables"
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(tdir / "master_subject_v3.csv")
    updrs = pd.read_csv(tdir / "updrs_complete_37_paired.csv")
    tbm = pd.read_csv(tdir / "mri_t1_tbm_physical_34.csv")
    scd = pd.read_csv(tdir / "step2_individualized_scd_34x47.csv")

    df = master.merge(updrs[["subject_id", "updrs_off", "updrs_on", "updrs_imp_abs", "updrs_imp_pct", "version"]], on="subject_id", how="left")
    df = df.merge(tbm[["subject_id", "GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]], on="subject_id", how="left")
    df = df.merge(scd[["subject_id", "SCD_Global_mm", "SCD_PFC_mm", "SCD_Parietal_mm"]], on="subject_id", how="left")

    targets = [
        ("Parietal Turn-Walk ON-OFF (tddr_cbsi_glm)", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF"),
        ("WholeNet Coherence ON-OFF", "WholeNet_coh_ON_minus_OFF"),
        ("PFC 3-way HbO (tddr_cbsi)", "tddr_cbsi_PFC_threeway"),
        ("Full-Cycle Duration % Change", "median_cycle_s_ON_minus_OFF_pct"),
        ("Straight-Walk Lap Duration % Change", "median_walk_lap_s_ON_minus_OFF_pct"),
        ("Prolonged >5s Turns ON-OFF", "prolonged_turn_gt5s_pct_ON_minus_OFF"),
    ]
    rows = []
    for clin in ["updrs_imp_pct", "updrs_imp_abs", "updrs_off", "updrs_on"]:
        for lbl, col in targets:
            sub = df[[clin, col]].dropna()
            r, pr = pearsonr(sub[clin], sub[col])
            rho, prho = spearmanr(sub[clin], sub[col])
            rows.append({"clinical_var": clin, "endpoint": lbl, "n": len(sub),
                         "r": round(r, 4), "p_r": round(pr, 6), "rho": round(rho, 4), "p_rho": round(prho, 6)})
    res = pd.DataFrame(rows)
    res["q_rho"] = np.round(multipletests(res["p_rho"], method="fdr_bh")[1], 6)
    res.to_csv(out_dir / "rechecked_clinical_correlations.csv", index=False)

    part_rows = []
    for lbl, x, y, covs in [
        ("UPDRS% vs Parietal Turn-Walk (ctrl SCD+PhysTBM+Aff)", "updrs_imp_pct", "tddr_cbsi_glm_Parietal_TurnWalk_ON_minus_OFF",
         ["SCD_Parietal_mm", "GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]),
        ("Cycle% vs PFC 3-way (ctrl SCD+PhysTBM+Aff)", "median_cycle_s_ON_minus_OFF_pct", "tddr_cbsi_PFC_threeway",
         ["SCD_PFC_mm", "GM_FPM_Composite_logJ_nl", "T1_global_affine_logdet_proxy"]),
    ]:
        n, dof, r, pr, rho, prho = partial_stats(df, x, y, covs)
        part_rows.append({"pair": lbl, "n": n, "df": dof, "partial_r": round(r, 4), "p_r": round(pr, 5),
                          "partial_rho": round(rho, 4), "p_rho": round(prho, 5)})
    pd.DataFrame(part_rows).to_csv(out_dir / "rechecked_partial_correlations.csv", index=False)
    print(f"Wrote safe non-overwriting outputs to {out_dir}")


if __name__ == "__main__":
    main()
