from study_paths import configured_path
# -*- coding: utf-8 -*-
from pathlib import Path
import pandas as pd

data_root = Path(configured_path('PD_FNIRS_ROOT', ''))
out_root = Path(configured_path('PD_WORK_ROOT', 'analysis_v2'))
out_root.mkdir(parents=True, exist_ok=True)

topo = pd.read_csv(data_root / "分析数据" / "全头通道拓扑_主montage.csv")
topo["x_mid"] = (topo["光源x"] + topo["探测器x"]) / 2.0
topo["y_mid"] = (topo["光源y"] + topo["探测器y"]) / 2.0


def macro_roi(y):
    if y < 18.0:
        return "PFC"
    if y < 26.0:
        return "Motor"
    if y < 32.0:
        return "Parietal"
    return "Occipital"


def hemisphere(x):
    if x < 19.9:
        return "R"
    if x > 20.1:
        return "L"
    return "Mid"


def fine_roi(row):
    m = row["macro_roi"]
    h = row["hemisphere"]
    if m == "Occipital":
        return "Occipital"
    if h == "Mid":
        return f"{m}_Mid"
    return f"{m}_{h}"


topo["macro_roi"] = topo["y_mid"].map(macro_roi)
topo["hemisphere"] = topo["x_mid"].map(hemisphere)
topo["fine_roi"] = topo.apply(fine_roi, axis=1)

# Verify exact channel counts against verified NirSmart 47-ch cap layout
assert len(topo) == 47, f"Expected 47 channels, got {len(topo)}"
expected_macro = {"PFC": 19, "Motor": 18, "Parietal": 8, "Occipital": 2}
actual_macro = topo["macro_roi"].value_counts().to_dict()
assert actual_macro == expected_macro, f"Macro ROI mismatch: {actual_macro}"

expected_fine = {
    "PFC_R": 9,
    "PFC_L": 9,
    "PFC_Mid": 1,
    "Motor_R": 9,
    "Motor_L": 9,
    "Parietal_R": 4,
    "Parietal_L": 4,
    "Occipital": 2,
}
actual_fine = topo["fine_roi"].value_counts().to_dict()
assert actual_fine == expected_fine, f"Fine ROI mismatch: {actual_fine}"

out_cols = [
    "通道",
    "光源编号",
    "探测器编号",
    "x_mid",
    "y_mid",
    "源探距离",
    "hemisphere",
    "macro_roi",
    "fine_roi",
]
topo[out_cols].to_csv(out_root / "roi_channels_v2.csv", index=False, encoding="utf-8-sig")
print("ROI_MAP_OK", actual_macro, actual_fine)
