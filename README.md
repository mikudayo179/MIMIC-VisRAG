# MIMIC-VisRAG

我想研究同一患者多次住院的胸片和放射科报告能否用于多模态检索。现阶段先确定一组胸片能否可靠地归到该患者的某次住院。

## 关联方法

按患者和检查归并多张胸片，用检查时间查找同一患者的住院区间，入院、出院时刻均计入。只有时间一致、恰好命中一次住院且没有冲突的急诊证据，才填入 `hadm_id`。入院前的急诊检查另列。无法确定归属的检查仍保存在患者名下。

原生报告按患者目录和 `study_id` 定位。报告缺失单独标记，不影响时间匹配。报告内容、自动标签和住院 ICD 诊断分开使用。

## 当前进度 · 2026-12-16

| 范围 | 患者 | 住院 | 检查 | 胸片 |
|---|---:|---:|---:|---:|
| CXR 患者及其全部住院记录 | 65,379 | 219,727 | 227,835 | 377,110 |
| 具备唯一住院候选 | 25,798 | 38,792 | 106,755 | 137,047 |
| 检索输入 | 25,796 | 38,789 | 106,713 | 136,994 |

7,058 名患者至少有两次住院各自匹配到胸片。116,436 次检查未命中住院，4,591 次同组时间冲突，53 次急诊与住院证据不一致。检索输入额外剔除了 42 次报告原文完全重复的检查，保留原始患者分区。这些关联是时间窗口候选，尚待人工核验。

## 文件

- `sources.py`、`clinical.py` 读取影像清单、报告、住院、急诊转运与 ICD 记录。
- `linkage.py`、`timelines.py` 计算关联并生成患者时间线和分层索引。
- `quality.py`、`review.py`、`baseline_counts.py` 复查关联、生成待审样本、核对影像级公开汇总。
- `retrieval.py` 提供按检查读取报告及多张图片路径的接口。字段见[数据字典](DATA_DICTIONARY.md)。

## 本地复现

本次使用 Python 3.14.11 和 Pillow 13.0.0。请先取得各数据集授权。源文件和运行结果均须保存在获准的本地环境，放在仓库之外。

- `HOSP` 为 [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) 的解压目录，包含 patients、admissions、transfers、diagnoses_icd 和 procedures_icd 五张 CSV 表。
- `CXR` 包含 [CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) 的 2.0.0 metadata、split 两张未压缩 CSV 表、IMAGE_FILENAMES，以及 files 下的 JPG 和[原生报告](https://physionet.org/content/mimic-cxr/2.1.0/)。有分卷 ZIP 时核对字节数，有 CheXpert 和 NegBio 表时另算影像级基线。
- `NEW_OUT` 指向尚不存在的目录，父目录须存在。将下方三个占位符换成实际路径，含空格的路径保留引号。

```bash
python -m pip install Pillow==13.0.0
python -m unittest -v test_linkage
python build_cxr_encounter_corpus.py "HOSP" "CXR" "NEW_OUT"
```

主输出为 `patient_corpus.jsonl`、各层 CSV 索引、`qc_summary.json` 和 `run_manifest.json`。运行日志在 `qc/`。两参数的 `python linkage.py "HOSP" "CXR"` 只预览住院窗口，不核对急诊证据。

下一步先核验 80 次分层抽样检查，重点复查急诊证据和时间冲突，再用 [OpenBMB VisRAG](https://github.com/OpenBMB/VisRAG) 做小规模检索。尚未开展模型训练或检索评测。
