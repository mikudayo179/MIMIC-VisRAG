import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def match(hosp, cxr):
    admissions = defaultdict(list)
    invalid = 0
    for row in rows(hosp / "admissions.csv"):
        start, end = row["admittime"], row["dischtime"]
        if start and end and start <= end:
            admissions[row["subject_id"]].append((start, end, row["hadm_id"]))
        else:
            invalid += 1

    # 同次检查可能有多张影像，先按检查归并，避免重复计数。
    studies = defaultdict(set)
    for row in rows(cxr / "mimic-cxr-2.0.0-metadata.csv"):
        time = row["StudyTime"].split(".")[0]
        if not time:
            raise ValueError("Missing StudyTime")
        stamp = datetime.strptime(row["StudyDate"] + time.zfill(6), "%Y%m%d%H%M%S")
        studies[row["subject_id"], row["study_id"]].add(stamp.isoformat(" "))

    patients, visits = set(), set()
    matched = outside = ambiguous = inconsistent = missing = 0
    for (patient, study), times in studies.items():
        if len(times) != 1:
            inconsistent += 1
            continue
        report = cxr / "files" / f"p{patient[:2]}" / f"p{patient}" / f"s{study}.txt"
        if not report.is_file() or not report.stat().st_size:
            missing += 1
            continue

        when = next(iter(times))
        # 两端都计入；若同时命中多次住院，不指定其中任何一次。
        hits = [visit for start, end, visit in admissions[patient] if start <= when <= end]
        if len(hits) == 1:
            matched += 1
            patients.add(patient)
            visits.add(hits[0])
        elif hits:
            ambiguous += 1
        else:
            outside += 1

    print(f"Invalid admission intervals: {invalid:,}")
    print(f"Inconsistent study times: {inconsistent:,}")
    print(f"Missing or empty reports after time check: {missing:,}")
    print(f"Outside admission intervals: {outside:,}")
    print(f"Multiple matching admissions: {ambiguous:,}")

    print(f"Matched studies: {matched:,} / {len(studies):,}")
    print(f"Admissions: {len(visits):,}")
    print(f"Patients: {len(patients):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hosp", type=Path)
    parser.add_argument("cxr", type=Path)
    args = parser.parse_args()
    match(args.hosp, args.cxr)
