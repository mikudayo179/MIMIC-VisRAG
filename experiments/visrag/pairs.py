"""Training pair index. Preserve all intervening admissions when checking adjacency."""

import csv
import json
from collections import defaultdict
from datetime import datetime

from support import check
from support import key_rows as rows

FIELDS = (
    "split",
    "subject_id",
    "prior_hadm_id",
    "current_hadm_id",
    "prior_last_study_id",
    "current_first_study_id",
    "prior_studies",
    "current_studies",
    "time_tie",
    "first_pair_for_patient",
)


def candidates(corpus):
    subjects = {
        r["subject_id"]
        for r in rows(corpus / "patient_index.csv")
        if r["split"] == "train" and int(r["n_matched_encounters"]) >= 2
    }
    admissions = defaultdict(list)
    studies = defaultdict(list)
    for visit in rows(corpus / "encounter_index.csv"):
        p = visit["subject_id"]
        if p in subjects:
            check(visit["split"] == "train", "visit split")
            admissions[p].append(visit)
    with (corpus / "model_input/train.jsonl").open(encoding="utf8") as f:
        for item in map(json.loads, f):
            p = item["subject_id"]
            if p in subjects:
                check(
                    item["split"] == "train" and item["method"] == "inpatient", "invalid encounter"
                )
                studies[p, item["hadm_id"]].append((item["time_min"], item["study_id"]))
    for entries in studies.values():
        entries.sort()
    for p in sorted(subjects):
        visits = sorted(admissions[p], key=lambda v: (v["admittime"], v["hadm_id"]))
        if any(v["admission_valid"] != "1" for v in visits):
            continue
        first = 1
        for a, b in zip(visits, visits[1:]):
            if datetime.fromisoformat(a["dischtime"]) >= datetime.fromisoformat(b["admittime"]):
                continue
            h1, h2 = a["hadm_id"], b["hadm_id"]
            left, right = studies[p, h1], studies[p, h2]
            if not left or not right:
                continue
            check(left[-1][0] < right[0][0] and h1 != h2, "time order")
            tie = int(
                (len(left) > 1 and left[-1][0] == left[-2][0])
                or (len(right) > 1 and right[0][0] == right[1][0])
            )
            yield (
                "train",
                p,
                h1,
                h2,
                left[-1][1],
                right[0][1],
                str(len(left)),
                str(len(right)),
                str(tie),
                str(first),
            )
            first = 0


def train_pairs(corpus, existing, out):
    expected = list(candidates(corpus))
    if existing is not None:
        check(
            expected == [tuple(r[k] for k in FIELDS) for r in rows(existing)],
            "inconsistent train pair index",
        )
        return existing
    dest = out / "pairs_train.csv"
    with dest.open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(expected)
    return dest
