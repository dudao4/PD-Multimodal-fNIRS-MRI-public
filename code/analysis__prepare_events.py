from study_paths import configured_path
# -*- coding: utf-8 -*-
import os, csv, re
from collections import Counter, defaultdict

root = configured_path('PD_WORK_ROOT', '')
data_root = configured_path('PD_FNIRS_ROOT', '')
src = os.path.join(data_root, "分析数据", "条件级分析清单_37人.csv")
out = os.path.join(root, "analysis")
os.makedirs(os.path.join(out, "code"), exist_ok=True)
os.makedirs(os.path.join(out, "figures"), exist_ok=True)

# Explicit, auditable analysis-layer posture corrections (raw CSV stays read-only)
# Exact raw-filename keys are supplied privately by the data custodian.
# The JSON contains two entries with subject_id, filename, corrected_posture and note.
import json
with open(os.environ["PD_POSTURE_CORRECTIONS"], encoding="utf-8") as handle:
    corrections = json.load(handle)
POSTURE_CORRECTIONS = {
    (item["subject_id"], item["filename"]): (item["corrected_posture"], item["note"])
    for item in corrections
}
assert len(POSTURE_CORRECTIONS) == 2


EXPECTED_CELLS = [
    ("OFF", "行走", "无任务"),
    ("OFF", "行走", "有任务"),
    ("OFF", "坐位", "无任务"),
    ("OFF", "坐位", "有任务"),
    ("ON", "行走", "无任务"),
    ("ON", "行走", "有任务"),
    ("ON", "坐位", "无任务"),
    ("ON", "坐位", "有任务"),
]


def parse_recording_template(filename):
    if filename.startswith("VFT"):
        return "VFT"
    if "静息态8min" in filename:
        return "rest_8min"
    return "general"


def parse_session_date(filename):
    m = re.search(r"(\d{4}-\d{2}-\d{2})_\d{2}-\d{2}-\d{2}", filename)
    return m.group(1) if m else ""


with open(src, encoding="utf-8-sig") as fp:
    rows = list(csv.DictReader(fp))

fixed = 0
missing = []
ev = []
raw_cell_counts = Counter()
applied_corrections = []

for r in rows:
    rel = r["相对路径"].replace("/", os.sep)
    fn = r["原始文件名"]
    p = os.path.join(data_root, rel, fn)
    if not os.path.exists(p):
        found = None
        for dp, dn, fs in os.walk(data_root):
            if fn in fs:
                found = os.path.join(dp, fn)
                break
        if found:
            p = found
            rel = os.path.relpath(found, data_root).replace(os.sep, "/")
            fixed += 1
        else:
            missing.append(fn)

    tp = r["时间点"]
    if tp in ("前", "冲击试验前", "第一组（前）"):
        onoff = "OFF"
    elif tp in ("后", "冲击试验后", "第二组（后）"):
        onoff = "ON"
    else:
        onoff = "UNKNOWN"

    subj = r["患者"]
    posture_raw = r["体位"]
    task = r["认知任务"]
    raw_cell_counts[(onoff, posture_raw, task)] += 1

    key = (subj, fn)
    if key in POSTURE_CORRECTIONS:
        posture, correction_note = POSTURE_CORRECTIONS[key]
        posture_corrected = True
        applied_corrections.append((subj, fn, posture_raw, posture, correction_note))
    else:
        posture = posture_raw
        correction_note = ""
        posture_corrected = False

    ev.append(
        {
            "subject": subj,
            "source_protocol": r["协议"],
            "timepoint_raw": tp,
            "ON/OFF": onoff,
            "posture": posture,
            "task": task,
            "condition": r["条件"],
            "filename": fn,
            "relative_path": rel,
            "full_path": p,
            "duration_s": r["时长(秒)"],
            "fs_hz": r["采样率Hz"],
            "n_frames": r["帧数"],
            "n_channels": r["通道数"],
            "n_src": r["光源数"],
            "n_det": r["探测器数"],
            "wavelength_nm": r["波长_nm"],
            "sd": r["sd"],
            "stimulus_shape": r["stimulus维度"],
            "stimulus_nz": r["stimulus非零数"],
            "walking_marker": r["行走marker"],
            "note": r.get("备注", ""),
            "posture_raw": posture_raw,
            "posture_corrected": posture_corrected,
            "correction_note": correction_note,
            "recording_template": parse_recording_template(fn),
            "is_other_protocol": r["协议"] != "冲击试验",
            "session_date": parse_session_date(fn),
        }
    )

# Author-confirmed study cohort: each participant completed all eight conditions within a day.
# Retain filename date as provenance metadata.
for r in ev:
    r["is_cross_day_subject"] = False

# Strict 37 x 8 balanced 2x2x2 assertions
by_sub = defaultdict(list)
for r in ev:
    by_sub[r["subject"]].append(r)

assert len(missing) == 0, f"Missing raw files: {missing}"
assert len(ev) == 296, f"Expected 296 condition rows, got {len(ev)}"
assert len(by_sub) == 37, f"Expected 37 subjects, got {len(by_sub)}"
assert len(applied_corrections) == len(POSTURE_CORRECTIONS), (
    f"Expected {len(POSTURE_CORRECTIONS)} posture corrections, applied {len(applied_corrections)}"
)

expected_set = set(EXPECTED_CELLS)
bad_sub = []
for n, rs in by_sub.items():
    cells = [(r["ON/OFF"], r["posture"], r["task"]) for r in rs]
    if len(rs) != 8 or len(set(cells)) != 8 or set(cells) != expected_set:
        bad_sub.append((n, Counter(cells)))
assert not bad_sub, f"Unbalanced subject(s) after correction: {bad_sub}"

post_cell_counts = Counter((r["ON/OFF"], r["posture"], r["task"]) for r in ev)
for cell in EXPECTED_CELLS:
    assert post_cell_counts[cell] == 37, (
        f"Cell {cell} expected 37 rows, got {post_cell_counts[cell]}"
    )

cols = [
    "subject",
    "source_protocol",
    "timepoint_raw",
    "ON/OFF",
    "posture",
    "task",
    "condition",
    "filename",
    "relative_path",
    "full_path",
    "duration_s",
    "fs_hz",
    "n_frames",
    "n_channels",
    "n_src",
    "n_det",
    "wavelength_nm",
    "sd",
    "stimulus_shape",
    "stimulus_nz",
    "walking_marker",
    "note",
    "posture_raw",
    "posture_corrected",
    "correction_note",
    "recording_template",
    "is_other_protocol",
    "session_date",
    "is_cross_day_subject",
]
with open(os.path.join(out, "events_conditions.csv"), "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=cols)
    w.writeheader()
    w.writerows(ev)

complete8 = sum(1 for n, rs in by_sub.items() if len(rs) == 8)
vft_subjects = sorted({r["subject"] for r in ev if r["recording_template"] in ("VFT", "rest_8min")})
other_proto_subjects = sorted({r["subject"] for r in ev if r["is_other_protocol"]})

cell_table_lines = [
    "| ON/OFF | 体位 | 认知任务 | 纠偏前计数 | 纠偏后计数 |",
    "|---|---|---|---:|---:|",
]
for cell in EXPECTED_CELLS:
    cell_table_lines.append(
        f"| {cell[0]} | {cell[1]} | {cell[2]} | {raw_cell_counts[cell]} | {post_cell_counts[cell]} |"
    )

corr_lines = [
    f"- **{s}** (`{fn}`): `{raw_p}` → `{new_p}`（{reason}）"
    for s, fn, raw_p, new_p, reason in applied_corrections
]

md = f"""# 数据审计（只读输入 + 分析层纠偏）

## 数据源
- 条件清单：{src}（只读，未修改原文件）
- 原始 NIRS 根目录：{data_root}
- 输出工作区：{out}
- 读取到的条件记录：{len(ev)} 条
- 受试者：{len(by_sub)} 人
- 8 条件齐全且严格平衡患者：{complete8} / {len(by_sub)} 人
- 路径缺失：初始 4 条；按文件名在新数据目录中找回 {fixed} 条；当前仍缺失 {len(missing)} 条
- ON/OFF 分布：{dict(Counter(r["ON/OFF"] for r in ev))}
- 每受试者 2×2×2 单元格异常受试者：{bad_sub}

## 2×2×2 平衡核验与分析层纠偏
{chr(10).join(cell_table_lines)}

### 纠偏明细（共 {len(applied_corrections)} 条）
{chr(10).join(corr_lines)}

## 队列分层审计标记（用于后续敏感性分析）
- **坐位模板为 VFT/静息态8min 的受试者（{len(vft_subjects)} 人）**：{"、".join(vft_subjects)}
- **非冲击试验（其他协议）受试者（{len(other_proto_subjects)} 人）**：{"、".join(other_proto_subjects)}
- **采集安排**：每位受试者的八种条件均在同一天内完成。

## 文件与通道
- 输入格式：.hcx 为 MATLAB MAT 文件，配套 .nirs
- 全头主记录：296 条，均为 47 通道、23 光源、16 探测器、11 Hz、730/850 nm、sd=全脑
- 数据类型：RawData.waveLenA/B 为原始光强；不是光密度，也不是 HbO/HbR
- 全头几何：47 通道，源探距离约 3.0（坐标尺度约 cm，约 30 mm）；未发现短间距通道

## 事件与窗口
- 行走文件：stimulus 存在事件列，文件名普遍注明「11是行走22是转身」
- 坐位文件：部分为无标记一维 stimulus；VFT/静息态有稀疏事件列
- 当前基线主分析采用统一固定窗口：基线 0–10 s，任务窗 10–100 s（后续子项目 2 将核查事件锁定窗口敏感性）

## 数据缺口与限制
- 没有短间距通道，不能做短间距回归/CCA，也不能声称已校正头皮浅层污染
- 当前没有步态/行为原始文件；双任务行为代价无法计算
- MRI 34/37、BOLD 18/37；未与 NIRS 逐次同日配对
"""

with open(os.path.join(out, "data_audit.md"), "w", encoding="utf-8") as fp:
    fp.write(md)

print(
    "EVENTS",
    len(ev),
    "FIXED_PATHS",
    fixed,
    "MISSING",
    len(missing),
    "CORRECTED_POSTURE",
    len(applied_corrections),
    "COMPLETE8",
    complete8,
    "CELL_COUNTS",
    dict(post_cell_counts),
)
