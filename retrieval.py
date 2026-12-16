"""研究输入。只读本地 JSONL，按检查返回文本和全部视图的路径。"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from clinical import check
from linkage import rows

PARTS = ("train", "validate", "test")


def read_examples(folder, cxr, split="train"):
    """读入数据后由调用方选择文本字段，本函数不加载或调用任何模型。"""
    root = Path(cxr).resolve()
    if split not in PARTS:
        raise ValueError("Unknown split")
    with (Path(folder) / f"{split}.jsonl").open(encoding="utf8") as f:
        for line in f:
            ex = json.loads(line)
            check(ex["split"] == split, "Wrong split")
            files = [Path(cxr) / p for p in ex["image_paths"]]
            check(all(p.resolve().is_relative_to(root) for p in files), "Outside image root")
            yield ex, files


def export(out, cxr):
    dest = out / "model_input"
    dest.mkdir()
    freq = Counter(
        r["report_sha256"] for r in rows(out / "study_encounter_link.csv") if r["eligible"] == "1"
    )
    with ExitStack() as stack:
        streams = {
            p: stack.enter_context((dest / (p + ".jsonl")).open("x", encoding="utf8", newline="\n"))
            for p in PARTS
        }
        held = csv.writer(
            stack.enter_context(
                (dest / "held_duplicate_text.csv").open("x", encoding="utf8", newline="")
            )
        )
        held.writerow(["study_id", "split", "report_sha256", "frequency"])
        with (out / "patient_corpus.jsonl").open(encoding="utf8") as f:
            for doc in map(json.loads, f):
                for visit in doc["encounters"]:
                    for study in visit["studies"]:
                        if not study["eligible"]:
                            continue
                        rep = study["report"]
                        key = rep["report_sha256"]
                        if freq[key] > 1:
                            held.writerow([study["study_id"], doc["split"], key, freq[key]])
                            continue
                        row = {
                            k: study[k]
                            for k in ("subject_id", "hadm_id", "study_id", "split", "time_min", "method")
                        }
                        row.update(
                            image_paths=[i["image_path"] for i in study["images"]],
                            report_text=rep["report_text"],
                            report_sha256=key,
                            report_path=rep["report_path"],
                        )
                        streams[doc["split"]].write(
                            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                        )
    partitions = {}
    seen = set()
    visits = defaultdict(set)
    sums = Counter()
    summary = {}
    for part in PARTS:
        pids = set()
        adms = set()
        n = images = 0
        for r, paths in read_examples(dest, cxr, part):
            p, h = r["subject_id"], r["hadm_id"]
            check(partitions.setdefault(p, part) == part, "patient leakage")
            check(r["report_sha256"] not in seen, "repeated report")
            check(
                paths and r["report_text"].strip() and h and r["method"] == "inpatient",
                "invalid example",
            )
            check(
                r["report_sha256"]
                in {
                    hashlib.sha256(r["report_text"].encode(enc)).hexdigest()
                    for enc in ("utf8", "utf-8-sig")
                },
                "report digest",
            )
            seen.add(r["report_sha256"])
            pids.add(p)
            adms.add(h)
            visits[p].add(h)
            n += 1
            images += len(paths)
        info = dict(subject_id=len(pids), hadm_id=len(adms), study_id=n, dicom_id=images)
        sums.update(info)
        summary[part] = info
    summary["all"] = dict(sums)
    summary["repeated_text_groups"] = sum(n > 1 for n in freq.values())
    summary["removed_studies"] = sum(n for n in freq.values() if n > 1)
    summary["multiple_visits"] = sum(len(v) > 1 for v in visits.values())
    check(sums["study_id"] + summary["removed_studies"] == sum(freq.values()), "retrieval loss")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
