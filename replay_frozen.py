"""Replay the frozen release into a new independent output directory."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    public_root = Path(__file__).resolve().parent
    target = args.output.resolve()
    if target.exists() or source in target.parents:
        raise SystemExit("Choose a new, separate output directory.")
    if not args.atlas.is_file():
        raise SystemExit("Brodmann atlas unavailable. Supply --atlas.")
    with (source / "SHA256_MANIFEST.csv").open(encoding="utf-8-sig") as stream:
        entries = list(csv.DictReader(stream))
    for item in entries:
        path = source / item["relative_path"]
        if digest(path) != item["sha256"]:
            raise RuntimeError("Source checksum failed: " + item["relative_path"])
    shutil.copytree(source, target)
    env = os.environ.copy()
    env["PD_BRODMANN_ATLAS"] = str(args.atlas.resolve())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for script in (public_root / "code").glob("*.py"):
        shutil.copy2(script, target / "code" / script.name)
    env["PD_WORK_ROOT"] = str(target / "work")
    cmds = [
        "recompute_harmonized_clinical.py",
        "run_mantel_permutation.py",
        "generate_main_figures_300dpi.py",
        "regenerate_v2_figures_300dpi.py",
        "render_dti_sitting_figure.py",
        "analysis_v4_mri__phase4_step4_3d_cortical_render.py",
        "build_submission_docx.py",
    ]
    report = {"source_manifest_count": len(entries), "commands": {}, "tables": {}, "images": {}}
    for name in cmds:
        result = subprocess.run([sys.executable, "-B", str(target / "code" / name)], cwd=target, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        report["commands"][name] = {"exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        (target / "replay_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(name, result.returncode, flush=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:])
    for name in ["updated_clinical_correlations.csv", "step2_scd_adjusted_partial_stats.csv", "stats_t1_vbm_tbm_physical_v2.csv", "mantel_permutation_bold_fnirs.csv"]:
        a = pd.read_csv(source / "tables" / name)
        b = pd.read_csv(target / "tables" / name)
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-5, atol=1e-7)
        report["tables"][name] = {"rows": len(a), "matches": True}
    for path in sorted(list((source / "figures").glob("*.png")) + list((source / "qc").glob("*.png"))):
        relative = path.relative_to(source)
        other = target / relative
        report["images"][str(relative)] = {"exists": other.is_file(), "identical_sha256": other.is_file() and digest(path) == digest(other)}
    (target / "replay_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Statistical checks passed. Replay report:", target / "replay_report.json")

if __name__ == "__main__":
    main()
