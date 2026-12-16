"""Patient-specific candidate windows and ICD context. No report-derived labels."""

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from linkage import interval, rows


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def prepare(hosp, cxr, out):
    print(datetime.now(timezone.utc).isoformat(), flush=True)
    cohort = {r["subject_id"] for r in rows(cxr / "mimic-cxr-2.0.0-metadata.csv")}
    patients = set()
    for r in rows(hosp / "patients.csv"):
        p = r["subject_id"]
        check(p and p not in patients, "patient PK error")
        patients.add(p)
    ct = Counter(cxr_subjects=len(cohort), iv_patients=len(patients), iv_overlap=len(cohort & patients))
    visits = defaultdict(dict)
    owner = {}
    issues = (out / "clinical_exceptions.csv").open("x", newline="", encoding="utf8")
    bad = csv.writer(issues)
    bad.writerow("source subject_id hadm_id transfer_id reason start_time end_time".split())
    for r in rows(hosp / "admissions.csv"):
        p, v = r["subject_id"], r["hadm_id"]
        check(p in patients and v and v not in owner, "Admission PK/FK error")
        owner[v] = p
        ct["admissions_total"] += 1
        a, b = r["admittime"], r["dischtime"]
        x, y = r["edregtime"], r["edouttime"]
        valid = interval(a, b)
        edvalid = interval(x, y)
        if not valid:
            ct["invalid_admissions_total"] += 1
            bad.writerow(["admissions", p, v, "", "invalid_admission", a, b])
        if p not in cohort:
            continue
        ct["cohort_admissions"] += 1
        ct["excluded_invalid_admissions"] += int(not valid)
        if (x or y) and not edvalid:
            bad.writerow(["admissions", p, v, "", "bad_ed_registration", x, y])
            ct["bad_ed_registration"] += 1
        visits[p][v] = dict(
            hadm_id=v,
            admittime=a,
            dischtime=b,
            edregtime=x,
            edouttime=y,
            admission_valid=int(valid),
            registration_valid=int(edvalid),
            diagnoses_icd=[],
            procedures_icd=[],
        )
    print("admissions", dict(ct), flush=True)
    ed = defaultdict(list)
    transfer_ids = set()
    for r in rows(hosp / "transfers.csv"):
        if r["eventtype"] != "ED":
            continue
        p, v, k = r["subject_id"], r["hadm_id"], r["transfer_id"]
        ct["all_ed_events"] += 1
        check(k and k not in transfer_ids, "ED transfer PK")
        transfer_ids.add(k)
        if p not in cohort:
            continue
        a, b = r["intime"], r["outtime"]
        ct["cohort_ed_events"] += 1
        if not interval(a, b) or (v and owner.get(v) != p):
            reason = "bad_ed_time" if not interval(a, b) else "bad_ed_owner"
            bad.writerow(["transfers", p, v, k, reason, a, b])
            ct[reason] += 1
            continue
        if v:
            ct["ed_with_hadm"] += 1
            visit = visits[p][v]
            ct["ed_equal_registration"] += int((a, b) == (visit["edregtime"], visit["edouttime"]))
        else:
            ct["ed_without_hadm"] += 1
        ed[p].append(dict(transfer_id=k, hadm_id=v, intime=a, outtime=b))
    issues.close()
    print("transfers", dict(ct), flush=True)
    for name in ("diagnoses_icd", "procedures_icd"):
        for r in rows(hosp / (name + ".csv")):
            p, v = r["subject_id"], r["hadm_id"]
            ct[name + "_rows"] += 1
            check(owner.get(v) == p, "ICD admission ownership conflict")
            if p not in cohort:
                continue
            ct[name + "_retained"] += 1
            code = [int(r["seq_num"]), r["icd_version"], r["icd_code"]]
            if name == "procedures_icd":
                code.append(r["chartdate"])
            visits[p][v][name].append(code)
    with (out / "clinical_context.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for p in sorted(cohort):
            ordered = sorted(visits.get(p, {}).values(), key=lambda v: (v["admittime"], v["hadm_id"]))
            for v in ordered:
                v["diagnoses_icd"].sort()
                v["procedures_icd"].sort()
            doc = dict(
                subject_id=p,
                in_patients=int(p in patients),
                encounters=ordered,
                ed_events=sorted(ed.get(p, []), key=lambda e: (e["intime"], e["transfer_id"])),
            )
            f.write(json.dumps(doc, separators=(",", ":")) + "\n")
    (out / "clinical_counts.json").write_text(json.dumps(ct, indent=2))
    print(dict(ct), datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
