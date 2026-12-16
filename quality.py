"""Independent joins, cross-format equality, keys and temporal containment."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime as dt
from datetime import timezone

from clinical import check
from linkage import rows


def validate(out):
    csv.field_size_limit(10000000)
    print(dt.now(timezone.utc).isoformat(), flush=True)

    def csvrows(name):
        return rows(out / (name + ".csv"))

    def jsonrows(name):
        with (out / (name + ".jsonl")).open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)

    def fields_agree(row, obj):
        return all(str(obj[k]) == v for k, v in row.items())

    def inc(name, p, h, n):
        P[name].add(p)
        if h:
            H[name].add(h)
        N[name] += 1
        I[name] += n

    P, H = defaultdict(set), defaultdict(set)
    N, I = Counter(), Counter()
    pat = set()
    hadm = set()
    events = set()
    bypart = defaultdict(Counter)
    st = set()
    imgs = set()
    part_pat = defaultdict(set)
    ct = Counter()
    reason = Counter()
    statuses = Counter()
    dist = Counter()
    filect = Counter()
    raw_pat = csvrows("patient_index")
    raw_vis = csvrows("encounter_index")
    raw_st = csvrows("study_encounter_link")
    raw_im = csvrows("image_index")
    raw_m = csvrows("corpus_master")
    raw_ex = csvrows("unmatched_or_ambiguous")
    raw_rep = jsonrows("staging/reports")
    raw_ed = csvrows("ed_evidence")
    raw_files = csvrows("file_issues")
    ed_strata = Counter()
    old_context = jsonrows("staging/clinical_context")
    for doc in jsonrows("patient_corpus"):
        p = doc["subject_id"]
        check(p and p not in pat, "duplicate patient")
        pat.add(p)
        part = doc["split"]
        bypart[part]["patients"] += 1
        pr = next(raw_pat)
        check(pr["subject_id"] == p and pr["split"] == part, "patient alignment")
        enc = doc["encounters"]
        prior = next(old_context)
        check(
            p == prior["subject_id"]
            and doc["ed_events"] == prior["ed_events"]
            and prior["encounters"] == [{k: x for k, x in v.items() if k != "studies"} for v in enc],
            "ICD/context round trip",
        )
        check([a["admittime"] for a in enc] == sorted(a["admittime"] for a in enc), "visit order")
        ed = {e["transfer_id"]: e for e in doc["ed_events"]}
        check(events.isdisjoint(ed.keys()) and len(ed) == len(doc["ed_events"]), "ed keys")
        events.update(ed)
        allst = []
        ph = set()
        for a in enc:
            h = a["hadm_id"]
            check(h and h not in hadm, "duplicate admission")
            hadm.add(h)
            er = next(raw_vis)
            check(er["subject_id"] == p and er["hadm_id"] == h and er["split"] == part, "encounter key")
            check(
                all(
                    str(a[k]) == er[k]
                    for k in (
                        "admittime",
                        "dischtime",
                        "edregtime",
                        "edouttime",
                        "admission_valid",
                        "registration_valid",
                    )
                ),
                "admission evidence",
            )
            vv = a["studies"]
            check(not vv or a["admission_valid"], "invalid admission attached")
            check(
                int(er["n_studies"]) == len(vv)
                and int(er["n_images"]) == sum(len(s["images"]) for s in vv),
                "visit counts",
            )
            check(
                int(er["n_diagnoses"]) == len(a["diagnoses_icd"])
                and int(er["n_procedures"]) == len(a["procedures_icd"]),
                "ICD counts",
            )
            check([s["time_min"] for s in vv] == sorted(s["time_min"] for s in vv), "study order")
            if vv:
                ph.add(h)
            for t in vv:
                check(h == t["hadm_id"] and t["status"] == "unique_match", "misplaced study")
                check(
                    t["window_start"] == a["admittime"] and t["window_end"] == a["dischtime"],
                    "wrong admission",
                )
            allst.extend(vv)
        un = doc["unassigned_studies"]
        check(
            all(not t["hadm_id"] and t["status"] != "unique_match" for t in un), "misplaced unassigned"
        )
        allst.extend(un)
        check(
            int(pr["n_studies"]) == len(allst)
            and int(pr["n_matched_encounters"]) == len(ph)
            and int(pr["n_images"]) == sum(len(s["images"]) for s in allst)
            and int(pr["n_encounters"]) == len(enc)
            and int(pr["n_unassigned"]) == len(un),
            "patient counts",
        )
        dist["2plus_linked_admissions"] += len(ph) > 1

        if ph:
            bypart[part]["linked_patients"] += 1
        bypart[part]["linked_admissions"] += len(ph)
        bypart[part]["studies"] += len(allst)
        for t in sorted(allst, key=lambda x: x["study_id"]):
            s = t["study_id"]
            h = t["hadm_id"]
            n = len(t["images"])
            method = t["method"]
            check(
                t["subject_id"] == p
                and t["split"] == part
                and s
                and s not in st
                and n == t["n_images"]
                and n > 0,
                "study integrity",
            )
            st.add(s)
            rep = t["report"]
            r = next(raw_rep)
            check(r == dict(subject_id=p, study_id=s, **rep), "report round trip")
            base = f"files/p{p[:2]}/p{p}/s{s}"
            check(rep["report_path"] == base + ".txt", "study/report identity")
            if rep["report_status"] == "study_path":
                check(
                    rep["report_text"].strip()
                    and rep["report_sha256"]
                    in {
                        hashlib.sha256(rep["report_text"].encode(enc)).hexdigest()
                        for enc in ["utf8", "utf-8-sig"]
                    },
                    "report digest",
                )
            filect[rep["report_status"]] += 1
            filect["missing_standard_heading"] += (
                not rep["has_standard_heading"] and rep["report_status"] == "study_path"
            )
            rr = next(raw_st)
            check(fields_agree(rr, {**t, **rep}), "link round trip")
            if t["ed_transfer_ids"] or t["registration_hadm_ids"]:
                check(next(raw_ed) == rr, "ED evidence lost")
            if not t["pair_complete"] or part == "quarantine":
                check(next(raw_files) == rr, "File exception lost")
            check(
                t["eligible"] == int(bool(h and t["pair_complete"] and part != "quarantine")),
                "eligibility conflict",
            )
            if not h:
                check(next(raw_ex) == rr, "unresolved lost")
                ct["held_out_studies"] += 1
            statuses[t["status"]] += 1
            reason[t["reason"]] += 1
            inc("all_studies", p, h, n)
            inc(method, p, h, n)
            inc("status_" + t["status"], p, h, n)
            actual = [dt.fromisoformat(i["image_time"]) for i in t["images"] if i["image_time"]]
            if len(actual) != n:
                check(t["status"] == "time_missing", "time_missing")
            # 用导出时间重新求交，不调用生产关联函数。主表的急诊编号不能替代住院编号。
            ed_strata[t["status"] + " / " + t["ed_status"]] += 1
            check(not t["stay_id"], "ED stay ID used without edstays")
            times = [dt.fromisoformat(i["image_time"]) for i in t["images"] if i["image_time"]]
            if len(times) < n:
                check(t["status"] == "time_missing" and not h, "missing time assigned")
            elif len(set(times)) > 1:
                check(not h and t["status"] == "time_conflict", "conflicting views assigned")
                ct["varying_at_second"] += len({v.replace(microsecond=0) for v in times}) > 1
            else:
                time = times[0]
                check(
                    time == dt.fromisoformat(t["time_min"]) == dt.fromisoformat(t["time_max"]),
                    "time range",
                )

                def contains(a, b, time=time):
                    return dt.fromisoformat(a) <= time <= dt.fromisoformat(b)

                hits = {
                    v["hadm_id"]
                    for v in enc
                    if v["admission_valid"] and contains(v["admittime"], v["dischtime"])
                }
                reg = {
                    v["hadm_id"]
                    for v in enc
                    if v["registration_valid"]
                    and v["admission_valid"]
                    and contains(v["edregtime"], v["edouttime"])
                }
                events_now = [e for e in ed.values() if contains(e["intime"], e["outtime"])]
                check("|".join(sorted(hits)) == t["candidate_hadm_ids"], "candidate set")
                check("|".join(sorted(reg)) == t["registration_hadm_ids"], "ED registration candidates")
                check(
                    "|".join(sorted(e["transfer_id"] for e in events_now)) == t["ed_transfer_ids"],
                    "ED transfer candidates",
                )
                ct["overlapping_inpatient_windows"] += len(hits) > 1
                if not hits:
                    check(not h and t["status"] == "unmatched", "outside study assigned")
                elif len(hits) > 1 or (reg | {e["hadm_id"] for e in events_now}) - hits:
                    check(not h and t["status"] == "ambiguous", "unresolved collision")
                else:
                    check(hits == {h} and t["status"] == "unique_match", "unique window lost")
                    check(contains(t["window_start"], t["window_end"]), "outside selected window")
                if t["transfer_id"]:
                    event = ed[t["transfer_id"]]
                    check(
                        event in events_now
                        and event["hadm_id"] == t["ed_hadm_id"]
                        and event["intime"] == t["intime"]
                        and event["outtime"] == t["outtime"],
                        "wrong ED evidence",
                    )
                if t["ed_status"] == "pre_admission":
                    check(
                        reg == {t["ed_hadm_id"]}
                        and not h
                        and len(events_now) == 1
                        and any(
                            a["hadm_id"] == t["ed_hadm_id"] and time < dt.fromisoformat(a["admittime"])
                            for a in enc
                        ),
                        "invalid ED evidence",
                    )
                if t["ed_status"] == "ed_only":
                    check(not h and not t["ed_hadm_id"], "ED only attached")
            if h:
                bypart[part]["linked_studies"] += 1
                bypart[part]["linked_images"] += n
            for im in t["images"]:
                i = im["dicom_id"]
                check(
                    i and i not in imgs and im["image_path"] == f"{base}/{i}.jpg",
                    "image repeated or path conflict",
                )
                imgs.add(i)
                filect[im["image_status"]] += 1
                filect["missing_view"] += not im["ViewPosition"]
                part_pat[im["source_split"]].add(p)
                bypart[part]["images"] += 1
                both = {**t, **im, **rep}
                check(
                    fields_agree(next(raw_im), both) and fields_agree(next(raw_m), both),
                    "image or text round trip",
                )
    for src in (
        raw_pat,
        raw_vis,
        raw_st,
        raw_im,
        raw_m,
        raw_ex,
        raw_rep,
        old_context,
        raw_ed,
        raw_files,
    ):
        check(next(src, None) is None, "extra output records")

    key = "status_unique_match"
    N.setdefault(key, 0)
    check(
        len(st) == sum(statuses.values())
        and len(imgs)
        == filect["size_ok"]
        + filect["listed_only"]
        + filect["missing_or_empty"]
        + filect["size_mismatch"]
        + filect["not_listed"],
        "total",
    )
    overlap = sum(len(v) for v in part_pat.values()) - len(pat)
    check(not overlap, "patient split leakage")
    bygroup = {k: dict(subject_id=len(P[k]), hadm_id=len(H[k]), study_id=N[k], dicom_id=I[k]) for k in N}
    clinical = json.loads((out / "staging" / "clinical_counts.json").read_text())
    for name in ("unique_match", "ambiguous", "time_missing", "time_conflict", "unmatched"):
        statuses.setdefault(name, 0)
    totals = dict(
        subject_id=len(pat),
        hadm_id=len(hadm),
        valid_ed_transfers=len(events),
        study_id=len(st),
        dicom_id=len(imgs),
    )
    check(
        totals["subject_id"] == clinical["cxr_subjects"]
        and totals["hadm_id"] == clinical["cohort_admissions"],
        "scope",
    )
    results = dict(
        scope="CXR subjects and their IV hospital records. All links are candidates.",
        inventory=clinical,
        cohort=totals,
        by_group=bygroup,
        by_status=statuses,
        reasons=reason,
        matched=bygroup[key],
        patient_encounter_image_rows=I[key],
        ed_by_inpatient_status=ed_strata,
        proportions=dict(
            study=N[key] / max(1, len(st)),
            image=I[key] / max(1, len(imgs)),
            patient=len(P[key]) / max(1, len(pat)),
        ),
        patient_splits=bypart,
        extra_split_memberships=overlap,
        counts=ct,
        longitudinal=dist,
        file_checks=filect,
        checked_zero=dict(
            duplicate_subject_id=0,
            duplicate_hadm_id=0,
            duplicate_study_id=0,
            duplicate_dicom_id=0,
            misassigned_selected_window=0,
            cross_patient_studies=0,
            incomplete_exception_export=0,
            report_path_mismatch=0,
            changed_report_bytes=0,
            orphan_export_rows=0,
        ),
        fraction_definition="All studies, images, patients in JPG metadata respectively. Admissions counted by distinct hadm_id.",
        human_review="No human decisions recorded at build time",
        visual_rag="not run",
    )
    check(sum(statuses.values()) == len(st), "status sum")
    print("verified", totals, dict(statuses), bygroup[key], dt.now(timezone.utc).isoformat())
    return results
