"""Offline metadata screening of candidate priors in one partition. Print only aggregate counts and durations."""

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
SPLITS = ("train", "validate", "test")
REASONS = (
    "eligible",
    "no_shared_frontal",
    "latest_current_ed",
    "other_latest",
    "unresolved_latest",
    "uncertain_boundary",
)


def load_pairs(corpus, pairs, split="train"):
    """Only training has a legacy builder. Never infer a split from the data."""
    check(split in SPLITS, "unknown partition")
    name = f"pairs_{split}.csv"
    if pairs is None:
        check(split == "train", "non-training partitions require --pairs")
    else:
        check(pairs.name == name, "wrong pair table name for partition")
    manifest = corpus / "run_manifest.json"
    outputs = read(manifest)["outputs"]
    names = [
        "study_encounter_link.csv",
        "image_index.csv",
        "patient_index.csv",
        "encounter_index.csv",
        "model_input/held_duplicate_text.csv",
    ]
    if pairs is None:
        names.append("model_input/train.jsonl")
    for filename in names:
        check(sha(corpus / filename) == outputs[filename]["sha256"], "corpus digest mismatch")
    if pairs is None:
        return [dict(zip(FIELDS, x, strict=True)) for x in candidates(corpus)]
    record = read(pairs.parent / "build_record.json")
    check(
        record["sources"] == sha(manifest) and record["files"].get(name) == sha(pairs),
        "pair table belongs to a different build",
    )
    table = list(rows(pairs))
    expected = record["counts"][split]
    check(table and len(table) == expected["pairs"], "pair count mismatch")
    check(
        all(tuple(r) == FIELDS and all(r.values()) and r["split"] == split for r in table),
        "pair schema or split mismatch",
    )
    check(len({r["subject_id"] for r in table}) == expected["patients"], "patient count mismatch")
    check(
        expected["timestamp_ties"] == 0 and all(r["time_tie"] == "0" for r in table),
        "unresolved endpoint tie",
    )
    check(
        len({(r["subject_id"], r["prior_hadm_id"], r["current_hadm_id"]) for r in table})
        == len(table),
        "duplicate admission pair",
    )
    return table


def check_visits(corpus, pairs, split):
    people = {r["subject_id"] for r in pairs}
    counts = {}
    for r in rows(corpus / "patient_index.csv"):
        p = r["subject_id"]
        if p in people:
            check(
                p not in counts and r["split"] == split and int(r["n_matched_encounters"]) >= 2,
                "patient owner or split",
            )
            counts[p] = int(r["n_encounters"])
    check(counts.keys() == people, "missing patient")
    visits = defaultdict(list)
    for r in rows(corpus / "encounter_index.csv"):
        p = r["subject_id"]
        if p in people:
            check(r["split"] == split and r["admission_valid"] == "1", "visit split or validity")
            visits[p].append((r["admittime"], r["hadm_id"], r["dischtime"]))
    adjacent = set()
    for p, count in counts.items():
        seq = sorted(visits[p])
        check(len(seq) == count == len({v[1] for v in seq}), "admission count mismatch")
        for prev, cur in zip(seq, seq[1:]):
            if datetime.fromisoformat(prev[2]) < datetime.fromisoformat(cur[0]):
                adjacent.add((p, prev[1], cur[1]))
    held = {r["study_id"] for r in rows(corpus / "model_input/held_duplicate_text.csv")}
    for r in pairs:
        check(
            (r["subject_id"], r["prior_hadm_id"], r["current_hadm_id"]) in adjacent,
            "admissions are not adjacent and separated",
        )
        check(
            held.isdisjoint([r["prior_last_study_id"], r["current_first_study_id"]]),
            "duplicate report at endpoint",
        )
    return people


def indices(corpus, people, split="train"):
    """Verify study spans against every image time, including studies outside admission windows."""
    history = defaultdict(dict)
    for r in rows(corpus / "study_encounter_link.csv"):
        p, s = r["subject_id"], r["study_id"]
        if p not in people:
            continue
        check(r["split"] == split and s not in history[p], "study owner or split")
        history[p][s] = r
    views, times, counts = defaultdict(set), defaultdict(set), Counter()
    for row in rows(corpus / "image_index.csv"):
        p, s = row["subject_id"], row["study_id"]
        if p not in people:
            continue
        check(
            row["split"] == row["source_split"] == split and s in history[p], "image owner or split"
        )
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


def by_person(pairs, history, views, split="train", *, decisions=None):
    result = defaultdict(list)
    selected = {}
    for r in pairs:
        p, a, b = r["subject_id"], r["prior_last_study_id"], r["current_first_study_id"]
        check(r["split"] == split and r["time_tie"] == "0", "split or endpoint tie")
        check(r["first_pair_for_patient"] == str(int(not result[p])), "first pair flag")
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
        keep = interval.eligible and p not in selected
        item = {**r, "shared_frontal": "|".join(sorted(shared))}
        if keep:
            selected[p] = item
        if decisions is not None:
            reason = interval.category
            if reason == "no_other_study":
                reason = "eligible" if interval.eligible else "no_shared_frontal"
            check(reason in REASONS, "unknown screening reason")
            decisions.append(
                dict(
                    item,
                    category=interval.category,
                    any_current_ed=int(interval.any_ed),
                    eligible=int(interval.eligible),
                    reason=reason,
                    earliest=int(keep),
                )
            )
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


def report(groups, split="train"):
    check(groups and all(groups), "empty cohort")
    first = summarize([seq[0] for seq in groups])
    full = summarize([item for seq in groups for item in seq])
    # Count a person just once at their first qualifying pair, even after multiple failures.
    patient_count = sum(any(x.eligible for x in seq) for seq in groups)
    return {
        "partition": split,
        "first_pair_per_patient": first,
        "all_pairs": full,
        "unique_patients_with_qualifying_pair": patient_count,
        "additional_patients_beyond_first_pair": patient_count - first["clear_shared_frontal"],
    }


def restrict_windows_output(out):
    """Set and verify the directory ACL before exporting any rows, without relying on icacls."""
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    # Pass the path as data, never as part of the PowerShell command.
    script = r"""
$ErrorActionPreference = 'Stop'
$path = $env:CXR_SCREEN_OUTPUT
$me = [Security.Principal.WindowsIdentity]::GetCurrent().User
$system = [Security.Principal.SecurityIdentifier]::new('S-1-5-18')
$acl = [Security.AccessControl.DirectorySecurity]::new()
$acl.SetAccessRuleProtection($true, $false)
foreach ($id in @($me, $system)) {
    $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new(
        $id, 'FullControl', 'ContainerInherit, ObjectInherit', 'None', 'Allow'))
}
[IO.Directory]::SetAccessControl($path, $acl)
$actual = [IO.Directory]::GetAccessControl($path)
$rules = @($actual.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
$allowed = @($me.Value, $system.Value) | Sort-Object -Unique
if (-not $actual.AreAccessRulesProtected -or $rules.Count -ne @($allowed).Count) {
    throw 'Unexpected output permissions'
}
foreach ($sid in $allowed) {
    $match = @($rules | Where-Object {
        $_.IdentityReference.Value -eq $sid -and $_.AccessControlType -eq 'Allow' -and
        $_.FileSystemRights -eq 'FullControl' -and $_.PropagationFlags -eq 'None' -and
        $_.InheritanceFlags -eq 'ContainerInherit, ObjectInherit'
    })
    if ($match.Count -ne 1) { throw 'Unexpected output permissions' }
}
"""
    subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-Command", script],
        env={**os.environ, "CXR_SCREEN_OUTPUT": str(out)},
        check=True,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def save_private(out, corpus, pairs, summary, selected, decisions=None):
    """Export local screening records only on explicit request."""
    from build_cxr_encounter_corpus import create_output_directory

    split = summary["partition"]
    check(split in SPLITS and all(r["split"] == split for r in selected), "wrong output partition")
    if decisions is not None:
        check(
            len(decisions) == summary["all_pairs"]["pairs"]
            and all(r["split"] == split and r["reason"] in REASONS for r in decisions),
            "bad decision rows",
        )
    out = out.resolve()
    create_output_directory(out, corpus, pairs.parent if pairs is not None else corpus)
    if os.name == "nt":
        restrict_windows_output(out)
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
    with (out / f"review_candidates_{split}.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    if decisions is not None:
        cols = (
            *FIELDS,
            "shared_frontal",
            "category",
            "any_current_ed",
            "eligible",
            "reason",
            "earliest",
        )
        with (out / f"pair_screening_{split}.csv").open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(decisions)
        counts = Counter(r["reason"] for r in decisions)
        write(
            out / "screening.json",
            dict(
                partition=split,
                processed=len(decisions),
                reasons={key: counts[key] for key in REASONS},
            ),
        )
    write(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument(
        "--pairs",
        type=Path,
        help="Verified pairs_<split>.csv beside build_record.json. Required outside train.",
    )
    parser.add_argument(
        "--private-out",
        type=Path,
        help="Optional new restricted folder outside repositories for the pair decisions and per-person candidate index.",
    )
    args = parser.parse_args()
    offline()
    pairs = load_pairs(args.corpus, args.pairs, args.split)
    people = check_visits(args.corpus, pairs, args.split)
    studies, views = indices(args.corpus, people, args.split)
    decisions = [] if args.private_out else None
    groups, selected = by_person(pairs, studies, views, args.split, decisions=decisions)
    summary = report(groups, args.split)
    check(len(selected) == summary["unique_patients_with_qualifying_pair"], "selection count")
    if args.private_out:
        save_private(args.private_out, args.corpus, args.pairs, summary, selected, decisions)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
