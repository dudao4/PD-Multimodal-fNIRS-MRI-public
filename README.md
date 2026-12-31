# PD-Multimodal-fNIRS-MRI

Analysis and figure-generation scripts for the within-participant Parkinson's disease fNIRS/MRI study (publication snapshot v2.3).

## Setup

Python 3.12; install dependencies with `python -m pip install -r requirements.txt`. See environment_versions.txt for the recorded environment. ANTs, dcm2niix, and atlas/template resources must be obtained separately.

## Reproduce the group-level Mantel results

Run `python code/run_mantel_permutation.py` from the repository. The included 7-ROI and 47-channel group matrices and node-order files support the exhaustive and fixed-seed permutation tests. Results are written to tables/mantel_permutation_bold_fnirs.csv.

## Reproduce the published tables and figures

Obtain the authorized de-identified publication snapshot from the corresponding authors. It includes the derived inputs, frozen QC figures and checksum manifest. Run:

```
python replay_frozen.py --source /path/to/publication_snapshot_v2.3 --output /path/to/new_output --atlas /path/to/Brodmann.nii.gz
```

The replay checks the original snapshot manifest, copies it to a new directory, overlays the public scripts and runs the archived numerical and rendering stages. Individual-level inputs are available subject to reasonable request, approvals and applicable data-use agreements.

## Raw-data and MRI processing

The archived stage scripts preserve the original analysis logic and require authorized raw recordings, matching tables, intermediate files and external templates. Configure the following environment variables before running the relevant stages:

| Variable | Contents |
|---|---|
| PD_WORK_ROOT | Isolated writable directory containing analysis, analysis_v2, analysis_v3_deep, analysis_v4_mri, release_package, release_package_v2 and release_v2_work as required by each stage |
| PD_FNIRS_ROOT | Authorized local fNIRS recordings and matching/index inputs |
| PD_MRI_ROOT | Authorized local MRI acquisitions |
| PD_LEADDBS_ROOT | Local Lead-DBS dependency tree with ANTs, dcm2niix, atlas and template resources |
| PD_MRI_TMP | Isolated MRI intermediate directory |
| PD_MRI_CACHE | Isolated MRI cache directory |
| PD_BRODMANN_ATLAS | Local Brodmann atlas NIfTI file for figure rendering |
| PD_POSTURE_CORRECTIONS | Private JSON file containing two event corrections (subject_id, filename, corrected_posture, note); obtainable from the data custodian |

Keep all raw datasets and identity mappings outside the repository. The legacy 27-pair clinical script requires a custodian-supplied local file at `PD_FNIRS_ROOT/分析数据/UPDRS_legacy_recovery_private.csv` with columns `subject`, `updrs_off`, `updrs_on`, `version`, and `source`. Run legacy stages only on isolated output copies. Some historical stage filenames and intermediate directory names refer to previous workflow versions; the published clinical analysis uses recompute_harmonized_clinical.py. The raw-to-publication pipeline is a collection of stage scripts with controlled dependencies, and the public code clean-up has not independently rerun every raw-image stage.

## Data and code

Only scripts, environment metadata, and group-level connectivity matrices are provided here. Contact the corresponding authors for authorized research data and provenance inputs.
