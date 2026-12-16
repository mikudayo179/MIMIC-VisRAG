"""Select a fixed training-only review set. Automatic tests never populate reviewer choices."""

import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime as dt
from pathlib import Path

from PIL import Image

from clinical import check
from linkage import interval, rows


def make(hosp, cxr, out):
    sizes = dict(inpatient=25, pre_admission=12, ed_only=8, unmatched=10, time_conflict=15, ambiguous=10)
    strata = defaultdict(list)
    rng = random.Random(20261216)
    flags = {}
    for r in rows(out / "study_encounter_link.csv"):
        if r["split"] != "train":
            continue
        key = r["status"]
        if not int(r["pair_complete"]):
            continue
        if key == "unique_match":
            key = "inpatient"
        if key == "unmatched" and r["ed_status"] in ("pre_admission", "ed_only"):
            key = r["ed_status"]
        if r["status"] == "time_conflict":
            flags[r["study_id"]] = "time_conflict"
        if r["status"] == "ambiguous":
            flags[r["study_id"]] = r["reason"]
        strata[key].append(r["study_id"])
    selection = [
        (k, s) for k, n in sizes.items() for s in rng.sample(sorted(strata[k]), min(n, len(strata[k])))
    ]
    sizes = {k: sum(a == k for a, s in selection) for k in sizes}
    wanted = {s for k, s in selection}
    studies = {}
    for r in rows(out / "study_encounter_link.csv"):
        if r["study_id"] in wanted:
            studies[r["study_id"]] = r
    people = {r["subject_id"] for r in studies.values()}
    raw = defaultdict(list)
    for r in rows(cxr / "mimic-cxr-2.0.0-metadata.csv"):
        if r["study_id"] in wanted:
            raw[r["study_id"]].append(r)
    admits = defaultdict(list)
    for a in rows(hosp / "admissions.csv"):
        if a["subject_id"] in people:
            admits[a["subject_id"]].append(
                [a[i] for i in ["hadm_id", "admittime", "dischtime", "edregtime", "edouttime"]]
            )
    ed = defaultdict(list)
    for a in rows(hosp / "transfers.csv"):
        if a["subject_id"] in people and a["eventtype"] == "ED":
            ed[a["subject_id"]].append([a[i] for i in ["transfer_id", "hadm_id", "intime", "outtime"]])
    audit = Counter()
    pack = []

    def uri(path):
        try:
            return Path(os.path.relpath(path, out)).as_posix()
        except ValueError:
            return path.resolve().as_uri()

    def gap(t, left, right):
        return max(0, (left - t).total_seconds(), (t - right).total_seconds())

    with (out / "review_sample.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            "case_id stratum subject_id study_id hadm_id status method flags images source_check human_decision reviewer review_date comment".split()
        )
        for j, (k, s) in enumerate(selection, 1):
            x = studies[s]
            p = x["subject_id"]
            t = dt.fromisoformat(x["time_min"])
            end = dt.fromisoformat(x["time_max"])
            base = cxr / "files" / ("p" + p[:2]) / ("p" + p)
            images = []
            for i in raw[s]:
                path = base / ("s" + s) / (i["dicom_id"] + ".jpg")
                check(i["subject_id"] == p, "metadata mismatch")
                with Image.open(path) as im:
                    im.load()
                    same = im.size == (int(i["Columns"]), int(i["Rows"]))
                    audit["dimension_disagreements"] += int(not same)
                    audit["decoded"] += 1
                    images.append(
                        [
                            uri(path),
                            i["ViewPosition"],
                            i["StudyDate"],
                            i["StudyTime"],
                            im.width,
                            im.height,
                            i["dicom_id"],
                        ]
                    )
            check(len(images) == int(x["n_images"]), "missing image")
            report = base / ("s" + s + ".txt")
            check(
                hashlib.sha256(report.read_bytes()).hexdigest() == x["report_sha256"],
                "original report mismatch",
            )
            audit["native_report_hash_agreement"] += 1
            ip = sorted(
                (a for a in admits[p] if interval(a[1], a[2])),
                key=lambda a: gap(t, dt.fromisoformat(a[1]), dt.fromisoformat(a[2])),
            )
            ev = sorted(
                (e for e in ed[p] if interval(e[2], e[3])),
                key=lambda a: gap(t, dt.fromisoformat(a[2]), dt.fromisoformat(a[3])),
            )
            included = [a[0] for a in ip if dt.fromisoformat(a[1]) <= t <= end <= dt.fromisoformat(a[2])]
            event = [e for e in ev if dt.fromisoformat(e[2]) <= t <= end <= dt.fromisoformat(e[3])]
            if x["method"] == "inpatient":
                check(included == [x["hadm_id"]], "admission mismatch")
            if k == "pre_admission":
                check(
                    not included
                    and len(event) == 1
                    and event[0][:2] == [x["transfer_id"], x["ed_hadm_id"]],
                    "ED mismatch",
                )
                check(
                    any(
                        a[0] == x["ed_hadm_id"]
                        and interval(a[3], a[4])
                        and dt.fromisoformat(a[3]) <= t <= end <= dt.fromisoformat(a[4])
                        for a in ip
                    ),
                    "registration mismatch",
                )
            if k == "time_conflict":
                check(t != end, "missing time conflict")
            if k == "ed_only":
                check(not included and len(event) == 1 and not event[0][1], "ED-only status")
            if k != "inpatient":
                check(not x["hadm_id"], "forced link")
            audit["cases"] += 1
            pack.append(
                dict(
                    case_id=j,
                    stratum=k,
                    link=x,
                    flags=flags.get(s, ""),
                    images=images,
                    report=report.read_text(encoding="utf8"),
                    source=uri(report),
                    admissions=ip,
                    ed=ev,
                )
            )
            writer.writerow(
                [
                    j,
                    k,
                    p,
                    s,
                    x["hadm_id"],
                    x["status"],
                    x["method"],
                    flags.get(s, ""),
                    len(images),
                    "checked",
                    "",
                    "",
                    "",
                    "",
                ]
            )
    (out / "review_summary.json").write_text(
        json.dumps(
            dict(
                seed=20261216,
                partition="train",
                strata=sizes,
                distinct_subjects=len(people),
                automatic=dict(audit),
                human_completed_at_build=0,
            ),
            indent=2,
        )
    )
    print(sizes, dict(audit), len(people))

    payload = json.dumps(pack, ensure_ascii=False).replace("<", r"\u003c")
    dest = out / "review_80.html"
    tpl = Path(__file__).with_name("review_template.html")
    if tpl.exists():
        dest.write_text(tpl.read_text(encoding="utf8").replace("/*CASES*/", payload), encoding="utf8")
    else:
        raise FileNotFoundError("review_template.html")


if __name__ == "__main__":
    make(*map(Path, sys.argv[1:]))
