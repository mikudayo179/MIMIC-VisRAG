"""Sensitivity analysis using published eligibility, not access to CXR-DB records."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from linkage import rows


def run(cxr, out):
    def label(labelname):
        return {(r["subject_id"], r["study_id"]) for r in rows(cxr / f"mimic-cxr-2.0.0-{labelname}.csv")}

    labels = label("chexpert")
    neg = label("negbio")
    w = defaultdict(list)
    for v in rows(out / "encounter_index.csv"):
        if v["admission_valid"] == "1":
            w[v["subject_id"]].append((v["admittime"], v["dischtime"], v["hadm_id"]))
    stats = Counter()
    got = set()
    patients = set()
    studies = set()
    allpairs = set()
    for r in rows(out / "image_index.csv"):
        p, s, when = r["subject_id"], r["study_id"], r["image_time"]
        allpairs.add((p, s))
        if (p, s) not in labels:
            continue
        stats["images_on_chexpert_keys"] += 1
        if not when:
            continue
        hits = [h for a, b, h in w[p] if a + ".000000" <= when <= b + ".000000"]
        seconds = [h for a, b, h in w[p] if a <= when[:19] <= b]
        stats["row_window_any_subsecond"] += bool(hits)
        stats["row_window_any_seconds"] += bool(seconds)
        stats["multiple_at_subsecond"] += len(hits) > 1
        stats["row_window_unique_subsecond"] += len(hits) == 1
        if r["method"] == "inpatient":
            stats["grouped_inpatient_images_on_these_keys"] += 1
        if len(hits) == 1:
            got.add(hits[0])
            patients.add(p)
            studies.add(s)
    stats.update(
        dict(
            chexpert_studies=len(labels),
            negbio_studies=len(neg),
            label_key_symmetric_difference=len(labels ^ neg),
            missing_label_keys=len(allpairs - labels),
            unrepresented_label_keys=len(labels - allpairs),
            local_row_level_hadm=len(got),
            local_row_level_patients=len(patients),
            local_row_level_studies=len(studies),
        )
    )
    info = dict(
        reference="https://physionet.org/content/mimic-cxr-ext-mimic-cxr-db/1.0/",
        reference_rows_accessed=False,
        reference_published=dict(images=377095, studies=227827, within_window=146333),
        local_counts=stats,
    )
    print(dict(stats))
    info["skip_reason"] = (
        "No local radiographs.csv or confirmed extension-specific access. No row-wise comparison."
    )
    info["row_agreement"] = None
    (out / "baseline_counts.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
