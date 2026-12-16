"""Build the all-CXR cohort, including every unresolved study."""

import csv
import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone

from clinical import check
from linkage import link, rows, stamp
from sources import path_for


def build(cxr, out):
    stage = out / "staging"
    print(datetime.now(timezone.utc).isoformat(), flush=True)
    splits = {}
    by_patient = defaultdict(set)
    for r in rows(cxr / "mimic-cxr-2.0.0-split.csv"):
        k = r["dicom_id"]
        check(k not in splits and k, "Duplicate or missing split ID")
        splits[k] = (r["subject_id"], r["study_id"], r["split"])
        by_patient[r["subject_id"]].add(r["split"])
    audit = {
        r["image_path"]: (int(r["image_bytes"]), r["status"]) for r in rows(stage / "file_audit.csv")
    }
    studies = defaultdict(list)
    owners = {}
    for r in rows(cxr / "mimic-cxr-2.0.0-metadata.csv"):
        p, s, i = r["subject_id"], r["study_id"], r["dicom_id"]
        check(
            p.isdecimal() and s.isdecimal() and re.fullmatch(r"[A-Za-z0-9-]+", i), "Invalid source key"
        )
        check(owners.setdefault(s, p) == p, "Cross-patient study")
        check(i in splits, "Duplicate DICOM or absent split ID")
        pid, sid, part = splits.pop(i)
        check((p, s) == (pid, sid), "Metadata/split conflict")
        path = f"files/p{p[:2]}/p{p}/s{s}/{i}.jpg"
        length, status = audit.pop(path, (0, "not_listed"))
        img = dict(
            dicom_id=i,
            StudyDate=r["StudyDate"],
            StudyTime=r["StudyTime"],
            image_time=stamp(r["StudyDate"], r["StudyTime"]),
            ViewPosition=r["ViewPosition"],
            Rows=r["Rows"],
            Columns=r["Columns"],
            image_path=path,
            image_bytes=length,
            image_status=status,
            source_split=part,
        )
        studies[p, s].append(img)
    check(not splits and not audit, "Unconsumed image inventory")
    print("studies", len(studies), flush=True)
    tables = {}
    counts = Counter()
    with ExitStack() as stack:

        def openout(name):
            return stack.enter_context((out / name).open("x", encoding="utf-8", newline=""))

        def emit(name, row):
            if name not in tables:
                tables[name] = csv.DictWriter(openout(name + ".csv"), fieldnames=list(row))
                tables[name].writeheader()
            tables[name].writerow(row)

        corpus = openout("patient_corpus.jsonl")
        source = stack.enter_context((stage / "reports.jsonl").open(encoding="utf8"))
        clinical = stack.enter_context((stage / "clinical_context.jsonl").open(encoding="utf8"))

        def report_reader():
            for line in source:
                yield json.loads(line)

        reports = report_reader()
        rep = next(reports, None)
        for line in clinical:
            doc = json.loads(line)
            p = doc["subject_id"]
            parts = by_patient[p]
            part = (
                next(iter(parts))
                if len(parts) == 1 and parts <= {"train", "validate", "test"}
                else "quarantine"
            )
            doc["split"] = part
            visits = {v["hadm_id"]: v for v in doc["encounters"]}
            for v in visits.values():
                v["studies"] = []
            doc["unassigned_studies"] = []
            all_studies = []
            while rep and rep["subject_id"] == p:
                s = rep["study_id"]
                imgs = sorted(studies.pop((p, s)), key=lambda i: (i["image_time"], i["dicom_id"]))
                check(rep["report_path"] == path_for(p, s), "Unexpected report source")
                ev = link(doc, [i["image_time"] for i in imgs])
                vid = ev["hadm_id"]
                ok = rep["report_status"] == "study_path" and all(
                    i["image_status"] in {"size_ok", "listed_only"} for i in imgs
                )
                eligible = int(bool(vid) and ok and part != "quarantine")
                head = dict(
                    subject_id=p,
                    study_id=s,
                    split=part,
                    **ev,
                    n_images=len(imgs),
                    pair_complete=int(ok),
                    eligible=eligible,
                )
                # 报告属于检查；同组多张图片只保留一份原文。
                report = {k: v for k, v in rep.items() if k not in ("subject_id", "study_id")}
                meta = {k: v for k, v in report.items() if k != "report_text"}
                flat = dict(**head, **meta)
                emit("study_encounter_link", flat)
                counts[head["status"]] += 1
                counts[head["method"] + "_studies"] += 1
                counts["eligible"] += eligible
                if not vid:
                    emit("unmatched_or_ambiguous", flat)
                if ev["ed_transfer_ids"] or ev["registration_hadm_ids"]:
                    emit("ed_evidence", flat)
                if not ok or part == "quarantine":
                    emit("file_issues", flat)
                for im in imgs:
                    index = dict(
                        subject_id=p,
                        hadm_id=vid,
                        study_id=s,
                        **im,
                        split=part,
                        status=head["status"],
                        method=head["method"],
                        ed_status=ev["ed_status"],
                        stay_id=ev["stay_id"],
                        eligible=eligible,
                        report_status=report["report_status"],
                        report_path=report["report_path"],
                    )
                    emit("image_index", index)
                    emit("corpus_master", dict(**flat, **im, report_text=report["report_text"]))
                study = dict(**head, report=report, images=imgs)
                if vid:
                    visits[vid]["studies"].append(study)
                else:
                    doc["unassigned_studies"].append(study)
                all_studies.append(study)
                rep = next(reports, None)
            check(all_studies, "Subject without studies")

            def key(st):
                return (st["time_min"], st["study_id"])

            doc["unassigned_studies"].sort(key=key)
            for v in visits.values():
                sub = v["studies"]
                sub.sort(key=key)
                admit = {
                    k: t for k, t in v.items() if k not in ("studies", "diagnoses_icd", "procedures_icd")
                }
                emit(
                    "encounter_index",
                    dict(
                        subject_id=p,
                        split=part,
                        **admit,
                        n_diagnoses=len(v["diagnoses_icd"]),
                        n_procedures=len(v["procedures_icd"]),
                        n_studies=len(sub),
                        n_images=sum(t["n_images"] for t in sub),
                        n_inpatient=sum(t["method"] == "inpatient" for t in sub),
                    ),
                )
            emit(
                "patient_index",
                dict(
                    subject_id=p,
                    in_patients=doc["in_patients"],
                    split=part,
                    n_encounters=len(visits),
                    n_valid_encounters=sum(v["admission_valid"] for v in visits.values()),
                    n_matched_encounters=sum(bool(v["studies"]) for v in visits.values()),
                    n_ed_events=len(doc["ed_events"]),
                    n_studies=len(all_studies),
                    n_images=sum(t["n_images"] for t in all_studies),
                    n_linked_studies=sum(bool(t["hadm_id"]) for t in all_studies),
                    n_linked_images=sum(t["n_images"] for t in all_studies if t["hadm_id"]),
                    n_unassigned=len(doc["unassigned_studies"]),
                ),
            )
            corpus.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")
        check(rep is None and not studies, "Unconsumed studies")
        for name in ["unmatched_or_ambiguous", "ed_evidence", "file_issues"]:
            if name not in tables:
                csv.writer(openout(name + ".csv")).writerow(tables["study_encounter_link"].fieldnames)
    print(dict(counts), datetime.now(timezone.utc).isoformat(), flush=True)


if __name__ == "__main__":
    from build_cxr_encounter_corpus import main

    main()
