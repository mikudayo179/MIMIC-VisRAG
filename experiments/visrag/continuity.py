"""Count other radiographs between consecutive hospital stays, including unassigned studies."""

import json
import re
from collections import Counter, defaultdict
from datetime import datetime

from sample import HEADER
from support import check
from support import key_rows as rows


def comparison_bucket(text):
    """Coarse lexical bins. Never turn the comparison field into a longitudinal label."""
    matches = list(HEADER.finditer(text))
    for i, m in enumerate(matches):
        if m[1].upper() != "COMPARISON":
            continue
        body = text[m.end() : matches[i + 1].start() if i + 1 < len(matches) else None]
        body = " ".join(body.split()).lower()
        if re.search(
            r"\b(none|no|without|unavailable|not available|not provided|not applicable|n/a)\b", body
        ):
            return "negative_or_unavailable_word"
        if re.search(
            r"\b(previous|prior|radiograph[s]?|x[- ]?ray[s]?|film[s]?|study|studies|chest|cxr|examination[s]?|image[s]?)\b",
            body,
        ):
            return "prior_or_imaging_word"
        if not re.search("[a-z]", body):
            return "empty_or_redacted"
        return "other"
    return "no_heading"


def summarize(corpus, pairs_file):
    raw = [x for x in rows(pairs_file) if x["first_pair_for_patient"] == "1"]
    pairs = {x["subject_id"]: (x["prior_last_study_id"], x["current_first_study_id"]) for x in raw}
    check(
        len(pairs) == len(raw) and all(x["split"] == "train" and x["time_tie"] == "0" for x in raw),
        "training first pairs",
    )
    sids = {s for a in pairs.values() for s in a}
    endpoints = {}
    history = defaultdict(list)
    for x in rows(corpus / "study_encounter_link.csv"):
        p = x["subject_id"]
        if p not in pairs:
            continue
        sid = x["study_id"]
        check(x["split"] == "train", "split")
        if sid in sids:
            check(
                sid in pairs[p]
                and x["time_min"] == x["time_max"]
                and x["status"] == "unique_match",
                "endpoint",
            )
            endpoints[sid] = x["time_min"]
        else:
            history[p].append((x["time_min"], x["time_max"], x["status"]))
    views = defaultdict(list)
    actual_between = set()
    linked_between = set()
    tied = set()
    missing = set()
    for x in rows(corpus / "image_index.csv"):
        p, s = x["subject_id"], x["study_id"]
        if p not in pairs:
            continue
        check(x["split"] == "train", "view split")
        if s in sids:
            views[s].append(x["ViewPosition"].strip().upper())
            continue
        lo, hi = (endpoints[t] for t in pairs[p])
        t = x["image_time"]
        if not t:
            missing.add(p)
        elif lo < t < hi:
            actual_between.add(p)
            if x["hadm_id"]:
                linked_between.add(p)
        elif t in (lo, hi):
            tied.add(p)
    buckets = {}
    with (corpus / "model_input/train.jsonl").open(encoding="utf-8") as f:
        for x in map(json.loads, f):
            p = x["subject_id"]
            if p in pairs and x["study_id"] == pairs[p][1]:
                check(x["split"] == "train", "report split")
                buckets[p] = comparison_bucket(x["report_text"])
    check(
        set(buckets) == set(pairs) and set(views) == sids and set(endpoints) == sids,
        "missing inputs",
    )
    counters = Counter()
    projection = Counter()
    gap_groups = Counter()
    for p, (a, b) in pairs.items():
        lo, hi = endpoints[a], endpoints[b]
        check(lo < hi, "time order")
        gap = (datetime.fromisoformat(hi) - datetime.fromisoformat(lo)).total_seconds() / 86400
        gap_groups[
            "under_30_days" if gap < 30 else "30_to_under_180" if gap < 180 else "180_or_more"
        ] += 1
        va, vb = set(views[a]), set(views[b])
        shared = bool(va & vb & {"AP", "PA"})
        va_front = bool(va & {"AP", "PA"})
        vb_front = bool(vb & {"AP", "PA"})
        unknown = "" in va | vb
        same = not unknown and sorted(views[a]) == sorted(views[b])
        between = p in actual_between
        stable_time = not between and p not in missing and p not in tied
        heading = buckets[p] == "prior_or_imaging_word"
        full_between = any(lo < x <= y < hi for x, y, _ in history[p] if x and y)
        projection[
            "same_known_signature"
            if same
            else "unknown_any"
            if unknown
            else "different_known_signature"
        ] += 1
        counters.update(
            dict(
                both_have_frontal=int(va_front and vb_front),
                share_frontal_projection=int(shared),
                shared_ap=int("AP" in va & vb),
                shared_pa=int("PA" in va & vb),
                any_intervening_image=int(between),
                whole_intervening_study=int(full_between),
                intervening_with_assigned_admission=int(p in linked_between),
                competing_endpoint_timestamp=int(p in tied),
                other_missing_image_time=int(p in missing),
                no_intervening_or_tied_or_missing=int(stable_time),
                shared_frontal_and_uninterrupted=int(stable_time and shared),
                identical_known_set_and_uninterrupted=int(stable_time and same),
                shared_frontal_uninterrupted_and_lexical_cue=int(
                    stable_time and shared and heading
                ),
            )
        )
    return {
        "split": "train",
        "one_first_pair_per_person": len(pairs),
        "studies": len(sids),
        "image_rows": sum(map(len, views.values())),
        "both_stays_only_one_eligible_study": sum(
            x["prior_studies"] == x["current_studies"] == "1" for x in raw
        ),
        "projection_composition": dict(projection),
        "comparison_field": dict(Counter(buckets.values())),
        "gap_days": dict(gap_groups),
        "counts": dict(counters),
        "scope": "Descriptive. Intervening frames include unmatched exams. Lexical cues do not establish which exam was compared.",
    }


def gaps(corpus, pairs_file):
    p = {r["subject_id"]: r for r in rows(pairs_file) if r["first_pair_for_patient"] == "1"}
    st = defaultdict(dict)
    for x in rows(corpus / "study_encounter_link.csv"):
        a = x["subject_id"]
        if a in p:
            check(x["split"] == "train", "unexpected partition")
            st[a][x["study_id"]] = (
                x["time_min"],
                x["time_max"],
                x["ed_status"],
                x["status"],
                x["ed_hadm_id"],
            )
    appointments = {
        r["hadm_id"]: (r["admittime"], r["dischtime"])
        for r in rows(corpus / "encounter_index.csv")
        if r["subject_id"] in p
    }
    last = Counter()
    spans = Counter()
    counts = Counter()
    bins = Counter()
    for a, r in p.items():
        b, c = r["prior_last_study_id"], r["current_first_study_id"]
        start = st[a][b][1]
        end = st[a][c][0]
        discharge = appointments[r["prior_hadm_id"]][1]
        admit = appointments[r["current_hadm_id"]][0]
        gap = sorted(x for s, x in st[a].items() if s not in (b, c) and start < x[0] <= x[1] < end)
        bins[str(min(len(gap), 3))] += 1
        if not gap:
            continue
        counts["any"] += 1
        counts["intervening_studies"] += len(gap)
        check(not any(x[3] == "unique_match" for x in gap), "intervening linked")
        counts["with_pre_admission"] += int(any(x[2] == "pre_admission" for x in gap))
        counts["with_pre_admission_current_hadm"] += int(
            any(x[2] == "pre_admission" and x[4] == r["current_hadm_id"] for x in gap)
        )
        counts["with_time_conflict"] += int(any(x[3] == "time_conflict" for x in gap))
        counts["with_study_strictly_outside_both_stays"] += int(
            any(
                datetime.fromisoformat(discharge)
                < datetime.fromisoformat(x[0])
                <= datetime.fromisoformat(x[1])
                < datetime.fromisoformat(admit)
                for x in gap
            )
        )
        top = [x for x in gap if x[1] == max(v[1] for v in gap)]
        if len(top) > 1:
            last["multiple_last"] += 1
        elif top[0][3] != "unmatched":
            last[top[0][3]] += 1
        else:
            last["unmatched_" + top[0][2]] += 1
        for x in gap:
            spans[x[3]] += 1
    check(sum(bins.values()) == len(p), "counts")
    return dict(
        first_pairs=len(p),
        counts=dict(counts),
        intervening_studies_by_status=dict(spans),
        latest_intervening_by_pair=dict(last),
        gap_study_count_capped_3=dict(bins),
    )
