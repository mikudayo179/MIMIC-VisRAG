"""Build study-level links and an offline retrieval index from authorized local extracts."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import baseline_counts
import clinical
import dictionary
import quality
import retrieval
import review
import sources
import timelines

CODE = Path(__file__).resolve().parent
VERSION = "2026-12-16.v2"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def create_output_directory(out, hosp, cxr):
    """Create an empty directory. Restrict Windows access before writing anything."""
    if (
        out.exists()
        or any(out.is_relative_to(p.resolve()) for p in (CODE, hosp, cxr))
        or any((d / ".git").exists() for d in out.parents)
    ):
        raise ValueError("Use a new, private folder outside repositories and source directories.")
    out.mkdir(mode=0o700)


def isolate(out, hosp, cxr):
    create_output_directory(out, hosp, cxr)
    if os.name == "nt":
        # 先限制新目录，再创建任何逐条记录。已有目录和源数据权限保持不变。
        raw = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"])
        sid = next(csv.reader([raw.decode("ascii", "replace")]))[-1]
        if not sid.startswith("S-1-"):
            raise RuntimeError("Cannot identify the local user")
        subprocess.run(
            [
                "icacls",
                str(out),
                "/inheritance:r",
                "/grant:r",
                f"*{sid}:(OI)(CI)F",
                "*S-1-5-18:(OI)(CI)F",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    (out / "staging").mkdir()
    (out / "qc").mkdir()


def manifest(hosp, cxr, out, started, mode):
    inputs = [
        hosp / (name + ".csv")
        for name in ("admissions", "patients", "diagnoses_icd", "procedures_icd", "transfers")
    ]
    inputs.extend([cxr / "IMAGE_FILENAMES", *sorted(cxr.glob("mimic-cxr-2.0.0-*.csv"))])
    report = dict(
        version=VERSION,
        started_utc=started,
        mode=mode,
        python=platform.python_version(),
        pillow=version("Pillow"),
        code_sha256={p.name: sha(p) for p in sorted(CODE.iterdir()) if p.suffix in (".py", ".html")},
        data_versions={
            "IV": "3.1",
            "CXR-JPG": "2.0.0 tables",
            "CXR": "extracted native reports; exact release unconfirmed",
            "MIMIC-IV-ED": "not used",
            "CXR-DB": "published aggregate only",
        },
        inputs={str(p): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in inputs},
        parameters=dict(
            hosp=str(hosp),
            cxr=str(cxr),
            out=str(out),
            time_resolution="microsecond, nearest half up",
            time_policy="any missing -> time_missing; multiple valid timestamps -> time_conflict",
            inpatient="same patient, closed interval, one admission and no conflicting ED evidence",
            emergency="transfers.ED stored separately; never supplies the assigned hadm_id",
            report_key="subject_id directory + study_id.txt",
            split="official",
            review_seed=20261216,
            duplicate_policy="exclude every byte-identical report group from retrieval inputs only",
        ),
        comparison="The local CheXpert-keyed count is separate from row-level CXR-DB validation.",
        outputs={
            p.relative_to(out).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(out.rglob("*"))
            if p.is_file() and p.name != "run_manifest.json" and "qc" not in p.relative_to(out).parts
        },
    )
    report["finished_utc"] = now()
    (out / "run_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )


def finish(out, stats):
    def get(path):
        return json.loads((out / path).read_text(encoding="utf8"))

    stats["retrieval"] = get("model_input/summary.json")
    stats["review"] = get("review_summary.json")
    stats["cxr_db"] = (
        get("baseline_counts.json")
        if (out / "baseline_counts.json").exists()
        else {"reference_rows_accessed": False}
    )
    for key in (
        "missing",
        "encoding_error",
        "empty",
        "missing_or_empty",
        "not_listed",
        "size_mismatch",
        "listed_only",
    ):
        stats["file_checks"].setdefault(key, 0)
    (out / "qc_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    dictionary.generate(out)


def run(hosp, cxr, out):
    started = now()
    isolate(out, hosp, cxr)
    stage = out / "staging"
    with (out / "qc/pipeline.log").open("x", encoding="utf8") as log, redirect_stdout(log):

        def step(fn, *args):
            print(now(), fn.__module__, fn.__name__, flush=True)
            return fn(*args)

        step(sources.image_files, cxr, stage)
        step(sources.reports, cxr, stage)
        step(clinical.prepare, hosp, cxr, stage)
        step(timelines.build, cxr, out)
        stats = step(quality.validate, out)
        step(review.make, hosp, cxr, out)
        step(retrieval.export, out, cxr)
        if all((cxr / f"mimic-cxr-2.0.0-{n}.csv").exists() for n in ("chexpert", "negbio")):
            step(baseline_counts.run, cxr, out)
        step(finish, out, stats)
        step(manifest, hosp, cxr, out, started, "full rebuild")
    print("Verified counts", stats["matched"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hosp", "cxr", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.hosp.resolve(), args.cxr.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
