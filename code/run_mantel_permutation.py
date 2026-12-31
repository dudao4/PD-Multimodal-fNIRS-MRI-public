"""
Standalone Reproducible Mantel Permutation Test Script (A6)
Reads anonymized group FC matrices and node orders from ../tables/matrices/:
  - 7-ROI (21 edges): exact exhaustive 7! = 5,040 simultaneous row/col permutations (two-sided |stat| >= |obs|)
  - 47-channel (1,081 edges): fixed-seed (20261226) 10,000 simultaneous row/col permutations, plus-one two-sided p
Writes ../tables/mantel_permutation_bold_fnirs.csv.
"""
import argparse
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def upper_vec(M: np.ndarray):
    iu = np.triu_indices(M.shape[0], k=1)
    return M[iu]


def mantel_exhaustive(A: np.ndarray, B: np.ndarray):
    n = A.shape[0]
    assert n <= 8, "Exhaustive permutation only practical for n <= 8"
    iu = np.triu_indices(n, k=1)
    a0 = A[iu]
    b0 = B[iu]
    ok0 = np.isfinite(a0) & np.isfinite(b0)
    r_obs = float(pearsonr(a0[ok0], b0[ok0])[0])
    rho_obs = float(spearmanr(a0[ok0], b0[ok0])[0])

    cnt_r = 0
    cnt_rho = 0
    n_perm = 0
    for perm in permutations(range(n)):
        idx = np.array(perm)
        Ap = A[np.ix_(idx, idx)][iu]
        ok = np.isfinite(Ap) & np.isfinite(b0)
        rp = float(pearsonr(Ap[ok], b0[ok])[0])
        rhop = float(spearmanr(Ap[ok], b0[ok])[0])
        if abs(rp) >= abs(r_obs) - 1e-12:
            cnt_r += 1
        if abs(rhop) >= abs(rho_obs) - 1e-12:
            cnt_rho += 1
        n_perm += 1
    return {
        "n_nodes": n,
        "n_edges": int(ok0.sum()),
        "method": "exhaustive_two_sided",
        "seed": "exact_all_permutations",
        "n_permutations": n_perm,
        "pearson_r": round(r_obs, 6),
        "mantel_p_pearson": round(cnt_r / n_perm, 8),
        "spearman_rho": round(rho_obs, 6),
        "mantel_p_spearman": round(cnt_rho / n_perm, 8),
    }


def mantel_mc(A: np.ndarray, B: np.ndarray, n_perm: int = 10000, seed: int = 20261226):
    n = A.shape[0]
    iu = np.triu_indices(n, k=1)
    a0 = A[iu]
    b0 = B[iu]
    ok0 = np.isfinite(a0) & np.isfinite(b0)
    r_obs = float(pearsonr(a0[ok0], b0[ok0])[0])
    rho_obs = float(spearmanr(a0[ok0], b0[ok0])[0])

    # Pre-rank B for fast Spearman when no NaNs
    has_nan = not np.all(ok0)
    b_vals = b0[ok0]
    b_c = b_vals - b_vals.mean()
    b_n = np.linalg.norm(b_c)
    b_rank = pd.Series(b_vals).rank().values
    b_rc = b_rank - b_rank.mean()
    b_rn = np.linalg.norm(b_rc)

    rng = np.random.default_rng(seed)
    cnt_r = 0
    cnt_rho = 0
    for _ in range(n_perm):
        idx = rng.permutation(n)
        Ap = A[np.ix_(idx, idx)][iu]
        if not has_nan:
            ac = Ap - Ap.mean()
            rp = float(np.dot(ac, b_c) / (np.linalg.norm(ac) * b_n + 1e-15))
            ar = pd.Series(Ap).rank().values
            arc = ar - ar.mean()
            rhop = float(np.dot(arc, b_rc) / (np.linalg.norm(arc) * b_rn + 1e-15))
        else:
            ok = np.isfinite(Ap) & np.isfinite(b0)
            rp = float(pearsonr(Ap[ok], b0[ok])[0])
            rhop = float(spearmanr(Ap[ok], b0[ok])[0])
        if abs(rp) >= abs(r_obs) - 1e-12:
            cnt_r += 1
        if abs(rhop) >= abs(rho_obs) - 1e-12:
            cnt_rho += 1

    return {
        "n_nodes": n,
        "n_edges": int(ok0.sum()),
        "method": "monte_carlo_plus_one_two_sided",
        "seed": str(seed),
        "n_permutations": n_perm,
        "pearson_r": round(r_obs, 6),
        "mantel_p_pearson": round((cnt_r + 1) / (n_perm + 1), 8),
        "spearman_rho": round(rho_obs, 6),
        "mantel_p_spearman": round((cnt_rho + 1) / (n_perm + 1), 8),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    mat_dir = args.pkg_dir / "tables" / "matrices"
    rows = []

    # 7-ROI exhaustive (5,040 permutations)
    b7 = np.load(mat_dir / "bold_rest_7x7_n18.npy")
    f7 = np.load(mat_dir / "fnirs_rest_7x7_n18.npy")
    r7 = mantel_exhaustive(b7, f7)
    r7["network"] = "7ROI_21edge_BOLD_vs_SitRest_fNIRS_n18"
    rows.append(r7)

    # 47-channel Config B (photo-consistent layout) fixed-seed 10,000 plus-one
    f47 = np.load(mat_dir / "fnirs_rest_47x47_n18.npy")
    for cname in ["B_PhotoConsistent_S1Right", "A_AsIs_S1Left", "C_AllFlipped_S1Right"]:
        bp = mat_dir / f"bold_rest_47x47_{cname}.npy"
        if bp.exists():
            b47 = np.load(bp)
            r47 = mantel_mc(b47, f47, n_perm=args.n_perm, seed=args.seed)
            r47["network"] = f"47ch_1081edge_{cname}_n18"
            rows.append(r47)

    out_df = pd.DataFrame(rows)
    cols = ["network", "n_nodes", "n_edges", "method", "seed", "n_permutations",
            "pearson_r", "mantel_p_pearson", "spearman_rho", "mantel_p_spearman"]
    out_df = out_df[cols]
    out_p = args.pkg_dir / "tables" / "mantel_permutation_bold_fnirs.csv"
    out_df.to_csv(out_p, index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
