"""按患者和检查时间归组。主表只采用正式住院窗口，急诊另列。"""

import csv
import re
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def stamp(date, raw):
    # 元数据以数字存储 HHMMSS，午夜前导零可能丢失。先解析时分秒，避免浮点截断。
    date, raw = (date or "").strip(), (raw or "").strip()
    if not re.fullmatch(r"[0-9]{8}", date) or not re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]+)?", raw):
        return ""
    hhmmss, _, fraction = raw.partition(".")
    try:
        t = datetime.strptime(date + hhmmss.zfill(6), "%Y%m%d%H%M%S")
        micros = int((Decimal("0." + fraction) * 1000000).to_integral_value(rounding=ROUND_HALF_UP))
        return t.replace(microsecond=micros).isoformat(" ", timespec="microseconds")
    except ValueError:
        return ""


def timestamp(value):
    if not value or not re.fullmatch(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d{1,6})?", value):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def interval(start, end):
    a, b = timestamp(start), timestamp(end)
    return a is not None and b is not None and a <= b


def link(doc, times):
    """同次检查只分配一次。时间异常优先于窗口匹配，报告缺失单独处理。"""
    valid = sorted(set(filter(None, times)))
    ev = dict(
        status="unmatched",
        method="none",
        reason="",
        hadm_id="",
        stay_id="",
        window_start="",
        window_end="",
        candidate_hadm_ids="",
        ed_transfer_ids="",
        registration_hadm_ids="",
        ed_hadm_id="",
        ed_status="not_evaluated",
        intime="",
        outtime="",
        transfer_id="",
        edregtime="",
        edouttime="",
        time_min=valid[0] if valid else "",
        time_max=valid[-1] if valid else "",
        n_timestamps=len(valid),
        missing_image_times=sum(not x for x in times),
    )
    if not times or not all(times) or any(timestamp(t) is None for t in valid):
        ev.update(status="time_missing", reason="missing_or_invalid_image_time")
        return ev

    ip = {v["hadm_id"]: v for v in doc["encounters"] if v["admission_valid"]}
    moments = [timestamp(t) for t in valid]

    def hits(a, b):
        lo, hi = timestamp(a), timestamp(b)
        return lo is not None and hi is not None and any(lo <= t <= hi for t in moments)

    admissions = [v for v in ip.values() if hits(v["admittime"], v["dischtime"])]
    ed = [e for e in doc["ed_events"] if hits(e["intime"], e["outtime"])]
    reg = [v for v in ip.values() if v["registration_valid"] and hits(v["edregtime"], v["edouttime"])]
    ev.update(
        candidate_hadm_ids="|".join(sorted(v["hadm_id"] for v in admissions)),
        ed_transfer_ids="|".join(sorted(e["transfer_id"] for e in ed)),
        registration_hadm_ids="|".join(sorted(v["hadm_id"] for v in reg)),
    )
    if len(valid) > 1:
        ev.update(status="time_conflict", reason="different_image_times")
        return ev

    # transfer_id 只是转运事件编号。没有 edstays 时 stay_id 保持空值。
    ev["ed_status"] = "no_event"
    if len(ed) > 1:
        ev["ed_status"] = "multiple_events"
    elif ed:
        e = ed[0]
        v = ip.get(e["hadm_id"])
        ev.update(
            transfer_id=e["transfer_id"],
            intime=e["intime"],
            outtime=e["outtime"],
            ed_hadm_id=e["hadm_id"],
            ed_status="ed_unconfirmed" if e["hadm_id"] else "ed_only",
        )
        if v:
            ev.update(edregtime=v["edregtime"], edouttime=v["edouttime"])
            if len(reg) == 1 and reg[0]["hadm_id"] == v["hadm_id"]:
                if moments[0] < timestamp(v["admittime"]):
                    ev["ed_status"] = "pre_admission"
                elif moments[0] <= timestamp(v["dischtime"]):
                    ev["ed_status"] = "overlap_same_admission"
    elif reg:
        ev["ed_status"] = "registration_only"

    if len(admissions) > 1:
        ev.update(status="ambiguous", reason="overlapping_admissions")
    elif not admissions:
        ev["reason"] = (
            "no_iv_patient"
            if not doc["in_patients"]
            else "outside_windows"
            if ip
            else "no_valid_admission"
        )
    else:
        v = admissions[0]
        if any(e["hadm_id"] != v["hadm_id"] for e in ed + reg):
            ev.update(status="ambiguous", reason="ed_evidence_conflicts")
        else:
            ev.update(
                status="unique_match",
                method="inpatient",
                reason="one_admission",
                hadm_id=v["hadm_id"],
                window_start=v["admittime"],
                window_end=v["dischtime"],
            )
    return ev


def preview(hosp, cxr):
    """兼容原来的两参数用法。只计算住院窗口，正式结果另以完整流程核对急诊证据。"""
    from collections import Counter, defaultdict

    visits = defaultdict(list)
    groups = defaultdict(list)
    owners = {}
    unique_ids = set()
    for r in rows(hosp / "admissions.csv"):
        if not r["hadm_id"] or r["hadm_id"] in unique_ids:
            raise ValueError("Duplicate admission")
        unique_ids.add(r["hadm_id"])
        if interval(r["admittime"], r["dischtime"]):
            visits[r["subject_id"]].append({**r, "admission_valid": 1, "registration_valid": 0})
    seen = set()
    for r in rows(cxr / "mimic-cxr-2.0.0-metadata.csv"):
        p, s, i = r["subject_id"], r["study_id"], r["dicom_id"]
        if not p or not s or not i or owners.setdefault(s, p) != p or i in seen:
            raise ValueError("Source key conflict")
        seen.add(i)
        groups[p, s].append(stamp(r["StudyDate"], r["StudyTime"]))
    results = Counter()
    for (p, _), times in groups.items():
        evidence = link(dict(encounters=visits[p], ed_events=[], in_patients=bool(visits[p])), times)
        results[evidence["status"]] += 1
    return dict(results)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=preview.__doc__)
    parser.add_argument("hosp", type=Path)
    parser.add_argument("cxr", type=Path)
    args = parser.parse_args()
    print("Inpatient-only preview without ED cross-check", preview(args.hosp, args.cxr))
