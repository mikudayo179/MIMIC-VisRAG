"""Field-level catalogue of record-bearing files. Contains no sample values."""

import csv
import sys
from pathlib import Path

D = """subject_id|ID|患者编号，跨表连接的第一层条件
hadm_id|ID?|住院编号。检查行仅唯一住院候选赋值。急诊记录保留源值
study_id|ID|一次影像检查的唯一编号，原生报告按此编号存放
dicom_id|ID|单张影像的唯一编号，文件名不含扩展名
in_patients|bool|是否在 IV patients 表找到相同患者
ed_status|enum|no_event 未见急诊，pre_admission 入院前双窗口，ed_only 无住院编号，ed_unconfirmed 未证实，overlap_same_admission 同次住院重合，registration_only 只有登记，multiple_events 多急诊，not_evaluated 时间异常
stay_id|ID?|仅用于独立 edstays，本版均为空。不得填 transfer_id
missing_image_times|int|时间缺失或解析失败的图片数
split|enum|JPG 官方患者分区 train/validate/test，冲突时 quarantine
source_split|enum|官方 split 表单张影像的分区
admittime|datetime|admissions 入院时间
dischtime|datetime|admissions 出院时间
edregtime|datetime?|admissions 急诊登记时间
edouttime|datetime?|admissions 离开急诊时间
admission_valid|bool|时间完整且入院不晚于出院
registration_valid|bool|急诊登记与离开时间完整且顺序有效
transfer_id|ID?|transfers 表 eventtype=ED 的事件编号，不是 stay_id
intime|datetime|ED 转运事件开始时间
outtime|datetime|ED 转运事件结束时间
StudyDate|string|原始去标识日期 YYYYMMDD
StudyTime|string|源 HHMMSS 小数时间，原始值可能缺前导零
image_time|datetime?|左补零并四舍五入至微秒的影像时间
ViewPosition|string?|原始投照体位，可空，不推断
Rows|int|元数据像素高度
Columns|int|元数据像素宽度
image_path|path|JPG 相对 CXR 根目录路径
image_bytes|int|图像文件字节数，文件缺失时为 0
zip_bytes|int?|ZIP 中央目录声明的解压字节数
image_status|enum|size_ok 归档字节数一致，listed_only 仅有文件清单，not_listed、size_mismatch、missing_or_empty 均不可用
image_paths|path[]|同次检查下的全部相对图像路径
report_path|path|CXR 原生报告相对路径，按患者目录及 s加检查号.txt 定位
report_status|enum|study_path 对应路径非空可读，missing、encoding_error、empty 各保留原状态
report_sha256|string?|报告原始字节的 SHA-256，非临床结论
report_text|string?|CXR 原始报告 UTF-8 正文。CSV 引号内可含换行，同检查多图重复原文
has_standard_heading|bool|是否含 FINDINGS 或 IMPRESSION 加冒号，不作为报告是否合格的判定
status|enum|unique_match 唯一住院匹配，ambiguous 住院重叠或急诊证据冲突，unmatched 无住院窗口，time_missing 至少一张时间无效，time_conflict 同组多个有效时间
method|enum|inpatient 正式住院窗口内，none 暂不分配。急诊证据另列
reason|enum|one_admission 唯一住院，overlapping_admissions 多次住院，ed_evidence_conflicts 急诊冲突，different_image_times 时间不一致，missing_or_invalid_image_time 缺时，no_iv_patient 无患者，no_valid_admission 无有效住院，outside_windows 窗口外
window_start|datetime?|唯一住院的入院时间，含边界
window_end|datetime?|唯一住院的出院时间，含边界
candidate_hadm_ids|ID list|命中至少一张影像时间的正式住院号，以竖线分隔。时间缺失时不分配
ed_transfer_ids|ID list|与至少一个有效时间戳相交的 ED 转运编号，以竖线分隔
registration_hadm_ids|ID list|与检查时间相交的急诊登记所属住院编号，以竖线分隔
ed_hadm_id|ID?|transfers 来源记录的住院编号，仅作急诊证据，不直接分配
time_min|datetime?|同次检查中最早有效影像时间
time_max|datetime?|同次检查中最晚有效影像时间
n_timestamps|int|同次检查不同有效时间戳个数
pair_complete|bool|同次检查所有影像均在本地可用且原生报告存在非空，非内容判定
eligible|bool|唯一住院候选、报告与图像齐全且分区合法，生成模型输入时另排除重复原文
n_images|int|本行对应的全部图片数，诊次行只计已关联图像
n_studies|int|本行的检查数，诊次行只计已关联检查
n_diagnoses|int|该住院 diagnoses_icd 条数
n_procedures|int|该住院 procedures_icd 条数
n_inpatient|int|住院窗口内检查数
n_encounters|int|该患者 IV 住院行数，含无效时间窗
n_valid_encounters|int|时间有效的住院行数
n_matched_encounters|int|至少有一次唯一候选检查的住院次数
n_ed_events|int|本患者通过时间与患者归属核查的 ED 事件数
n_linked_studies|int|该患者有唯一住院候选的检查数
n_linked_images|int|该患者有唯一住院候选的单张图片数
n_unassigned|int|未分配住院号的检查数
source|enum|admissions 或 transfers
start_time|datetime?|异常记录对应窗口原始起点
end_time|datetime?|异常记录对应窗口原始终点
flags|string?|抽查异常类型，原始判定依据见 reason
case_id|int|本批次复核序号 1 至 80
stratum|string|固定训练集抽查分层，随机种子 20261216
images|int|复核检查影像数
source_check|string|脚本来源复查状态，与人工结论分离
human_decision|string?|人工判定，生成时空白
reviewer|string?|复核人代号，生成时空白
review_date|date?|复核日期，生成时空白
comment|string?|本机受控复核备注
frequency|int|重复原文在去重前保守子集中的检查次数
encounters|array|患者所有住院记录，按入院时间排序，无效记录保留标记
ed_events|array|患者全部有效 ED 转运事件，按进入时间排序
studies|array|归入该次住院的检查列表，按时间排序
unassigned_studies|array|未分配住院的检查，结构同 encounters[].studies[]
diagnoses_icd|array|按序号排列，每项为 [seq_num,icd_version,icd_code]，编码作为字符串
procedures_icd|array|每项为 [seq_num,icd_version,icd_code,chartdate]，住院操作，非影像标签
report|object|检查级原始文本、来源及核验状态
"""
fields = {k: (t, v) for k, t, v in (a.split("|", 2) for a in D.splitlines())}


def generate(out):
    def columns(p):
        with (out / p).open(encoding="utf-8-sig", newline="") as f:
            return next(csv.reader(f))

    with (out / "data_dictionary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "field_path", "logical_type", "definition_zh"])

        def describe(name, cols, prefix=""):
            for k in cols:
                typ, meaning = fields[k]
                if name == "staging/file_audit.csv" and k == "status":
                    typ, meaning = fields["image_status"]
                if k == "images" and name.endswith("jsonl"):
                    typ, meaning = "array", "同次检查的图像记录"
                if k == "reason" and name == "staging/clinical_exceptions.csv":
                    meaning = "无效住院时间、登记时间或急诊转运时间、患者归属异常"
                w.writerow([name, prefix + k, typ, meaning])

        for p in sorted(p for d in [out, out / "staging", out / "model_input"] for p in d.glob("*.csv")):
            if p.name == "data_dictionary.csv":
                continue
            name = p.relative_to(out).as_posix()
            describe(name, columns(name))
        rep = "report_path report_status report_sha256 has_standard_heading report_text".split()
        describe("staging/reports.jsonl", ["subject_id", "study_id"] + rep)
        for name in ["patient_corpus.jsonl", "staging/clinical_context.jsonl"]:
            full = name.startswith("patient")
            describe(
                name,
                "subject_id in_patients ed_events encounters".split()
                + (["split", "unassigned_studies"] if full else []),
            )
            describe(name, "transfer_id hadm_id intime outtime".split(), "ed_events[].")
            describe(
                name,
                "hadm_id admittime dischtime edregtime edouttime admission_valid registration_valid diagnoses_icd procedures_icd".split()
                + (["studies"] if full else []),
                "encounters[].",
            )
            if not full:
                continue
            for pref in ["encounters[].studies[].", "unassigned_studies[]."]:
                describe(
                    name,
                    [k for k in columns("study_encounter_link.csv") if k not in rep]
                    + ["report", "images"],
                    pref,
                )
                describe(name, rep, pref + "report.")
                describe(
                    name,
                    "dicom_id StudyDate StudyTime image_time ViewPosition Rows Columns image_path image_bytes image_status source_split".split(),
                    pref + "images[].",
                )
        for name in ["model_input/*.jsonl"]:
            describe(
                name,
                "subject_id hadm_id study_id split method time_min image_paths report_path report_sha256 report_text".split(),
            )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
