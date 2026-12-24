"""Offline, training-only audit of candidate priors. Print only aggregate counts and durations."""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from pairs import FIELDS, candidates
from support import check, offline, read, sha, write
from support import key_rows as rows

FRONTAL = {"AP", "PA"}


def training_pairs(corpus, pairs):
    """Reuse the saved cohort if its provenance is available. Otherwise use the existing builder."""
    manifest = corpus / "run_manifest.json"
    outputs = read(manifest)["outputs"]
    names = ["study_encounter_link.csv", "image_index.csv"]
    if pairs is None:
        names += ["patient_index.csv", "encounter_index.csv", "model_input/train.jsonl"]
    for name in names:
        check(sha(corpus / name) == outputs[name]["sha256"], "corpus digest mismatch")
    if pairs is None:
        return [dict(zip(FIELDS, x, strict=True)) for x in candidates(corpus)]
    record = read(pairs.parent / "build_record.json")
    check(
        record["sources"] == sha(manifest) and record["files"]["pairs_train.csv"] == sha(pairs),
        "pair table belongs to a different build",
    )
    return list(rows(pairs))


def indices(corpus, people):
    """Verify study spans against every image time, including studies outside admission windows."""
    history = defaultdict(dict)
    for r in rows(corpus / "study_encounter_link.csv"):
        p, s = r["subject_id"], r["study_id"]
        if p not in people:
            continue
        check(r["split"] == "train" and s not in history[p], "study owner or split")
        history[p][s] = r
    views, times, counts = defaultdict(set), defaultdict(set), Counter()
    for row in rows(corpus / "image_index.csv"):
        p, s = row["subject_id"], row["study_id"]
        if p not in people:
            continue
        check(row["split"] == "train" and s in history[p], "image owner or split")
        views[p, s].add(row["ViewPosition"].strip().upper())
        times[p, s].add(row["image_time"])
        counts[p, s] += 1
    for p, records in history.items():
        for s, r in records.items():
            check(counts[p, s] == int(r["n_images"]) > 0, "image count mismatch")
            valid = sorted(t for t in times[p, s] if t)
            check(
                ("" in times[p, s]) == (int(r["missing_image_times"]) > 0)
                and len(valid) == int(r["n_timestamps"])
                and (valid or [""])[0] == r["time_min"]
                and (valid or [""])[-1] == r["time_max"],
                "inconsistent study time span",
            )
    return history, views


def emergency_before(r, current):
    if r["ed_status"] != "pre_admission" or r["ed_hadm_id"] != current["hadm_id"]:
        return False
    t = datetime.fromisoformat(r["time_min"])
    check(
        r["time_min"] == r["time_max"]
        and r["status"] == "unmatched"
        and not r["hadm_id"]
        and r["registration_hadm_ids"] == current["hadm_id"]
        and t < datetime.fromisoformat(current["window_start"])
        and all(
            datetime.fromisoformat(r[lo]) <= t <= datetime.fromisoformat(r[hi])
            for lo, hi in [("intime", "outtime"), ("edregtime", "edouttime")]
        ),
        "inconsistent emergency window",
    )
    return True


@dataclass(frozen=True)
class Interval:
    # A missing, tied or crossing time cannot establish a clean interval.
    category: str
    shared_frontal: bool
    any_ed: bool = False
    previous_hours: float | None = None
    ed_hours: float | None = None

    @property
    def eligible(self):
        return self.category == "no_other_study" and self.shared_frontal


def classify(studies, a, b, shared):
    """Find the latest earlier exam by image time. Never skip an unresolved nearest exam."""
    left, right = studies[a], studies[b]
    lo, hi = left["time_max"], right["time_min"]
    check(lo and hi and lo < hi, "invalid endpoints")
    gap = []
    for key, r in studies.items():
        if key in (a, b):
            continue
        start, end = r["time_min"], r["time_max"]
        if int(r["missing_image_times"]) or not start or not end:
            return Interval("uncertain_boundary", shared)
        if end < lo or start > hi:
            continue
        if not lo < start <= end < hi:
            return Interval("uncertain_boundary", shared)
        gap.append(r)
    if not gap:
        return Interval("no_other_study", shared)
    ed = [emergency_before(r, right) for r in gap]
    latest = max(r["time_max"] for r in gap)
    tied = [i for i, r in enumerate(gap) if r["time_max"] == latest]
    if len(tied) != 1 or gap[tied[0]]["time_min"] != latest:
        return Interval("unresolved_latest", shared, any(ed))
    if not ed[tied[0]]:
        return Interval("other_latest", shared, any(ed))
    end = datetime.fromisoformat(hi)
    hours = [(end - datetime.fromisoformat(t)).total_seconds() / 3600 for t in (lo, latest)]
    check(hours[0] > hours[1] > 0, "time order")
    return Interval("latest_current_ed", shared, True, *hours)


def by_person(pairs, history, views):
    result = defaultdict(list)
    selected = {}
    for r in pairs:
        p, a, b = r["subject_id"], r["prior_last_study_id"], r["current_first_study_id"]
        check(r["split"] == "train" and r["time_tie"] == "0", "split or endpoint tie")
        check((r["first_pair_for_patient"] == "1") == (not result[p]), "first pair flag")
        for s, visit in [(a, r["prior_hadm_id"]), (b, r["current_hadm_id"])]:
            st = history[p][s]
            check(
                st["hadm_id"] == visit
                and visit
                and st["status"] == "unique_match"
                and st["eligible"] == "1"
                and st["time_min"] == st["time_max"]
                and st["missing_image_times"] == "0",
                "ineligible endpoint",
            )
        left, right = history[p][a], history[p][b]
        check(
            datetime.fromisoformat(left["window_end"])
            < datetime.fromisoformat(right["window_start"]),
            "admissions not separated",
        )
        shared = views[p, a] & views[p, b] & FRONTAL
        interval = classify(history[p], a, b, bool(shared))
        if interval.eligible and p not in selected:
            selected[p] = {**r, "shared_frontal": "|".join(sorted(shared))}
        check(not result[p] or result[p][-1][0] < right["time_min"], "pair order")
        result[p].append((right["time_min"], interval))
    return [[r for _, r in seq] for seq in result.values()], list(selected.values())


def distribution(hours):
    if not hours:
        return None
    q = quantiles(hours, n=4, method="inclusive") if len(hours) > 1 else hours * 3
    return dict(n=len(hours), q1=q[0], median=median(hours), q3=q[2])


def summarize(intervals):
    latest = [i for i in intervals if i.category == "latest_current_ed"]
    counts = Counter(i.category for i in intervals)
    return {
        "pairs": len(intervals),
        "categories": dict(sorted(counts.items())),
        "intervening": len(intervals) - counts["no_other_study"] - counts["uncertain_boundary"],
        "with_current_ed": sum(i.any_ed for i in intervals),
        "clear_shared_frontal": sum(i.eligible for i in intervals),
        "ed_subset": {
            "previous_to_current_hours": distribution([i.previous_hours for i in latest]),
            "ed_to_current_hours": distribution([i.ed_hours for i in latest]),
            "previous_to_ed_hours": distribution([i.previous_hours - i.ed_hours for i in latest]),
            "ed_within_24h": sum(i.ed_hours <= 24 for i in latest),
            "previous_within_24h": sum(i.previous_hours <= 24 for i in latest),
        },
    }


def report(groups):
    check(groups and all(groups), "empty cohort")
    first = summarize([seq[0] for seq in groups])
    full = summarize([item for seq in groups for item in seq])
    # Count a person just once at their first qualifying pair, even after multiple failures.
    patient_count = sum(any(x.eligible for x in seq) for seq in groups)
    return {
        "partition": "train",
        "first_pair_per_patient": first,
        "all_pairs": full,
        "unique_patients_with_qualifying_pair": patient_count,
        "additional_patients_beyond_first_pair": patient_count - first["clear_shared_frontal"],
    }


def save_private(out, corpus, pairs, summary, selected):
    """Write the earliest qualifying pair per person only on explicit local request."""
    from build_cxr_encounter_corpus import isolate

    out = out.resolve()
    isolate(out, corpus, pairs.parent if pairs is not None else corpus)
    if os.name == "nt":
        subprocess.run(
            ["icacls", str(out), "/remove:g", "*S-1-3-4", "*S-1-5-32-544"],
            check=True,
            capture_output=True,
        )
    fields = [
        "split",
        "subject_id",
        "prior_hadm_id",
        "current_hadm_id",
        "prior_last_study_id",
        "current_first_study_id",
        "first_pair_for_patient",
        "shared_frontal",
    ]
    with (out / "review_candidates_train.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    write(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument(
        "--pairs", type=Path, help="Verified pairs_train.csv beside build_record.json"
    )
    parser.add_argument(
        "--private-out",
        type=Path,
        help="Optional new restricted folder outside repositories for the patient-level candidate index.",
    )
    args = parser.parse_args()
    offline()
    pairs = training_pairs(args.corpus, args.pairs)
    check(all(r["split"] == "train" for r in pairs), "expected training rows only")
    studies, views = indices(args.corpus, {r["subject_id"] for r in pairs})
    groups, selected = by_person(pairs, studies, views)
    summary = report(groups)
    check(len(selected) == summary["unique_patients_with_qualifying_pair"], "selection count")
    if args.private_out:
        save_private(args.private_out, args.corpus, args.pairs, summary, selected)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
