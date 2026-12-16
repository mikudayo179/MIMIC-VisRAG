"""源文件盘点和按患者、检查路径读原生报告。"""

import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone

from linkage import rows


def image_files(cxr, dst):
    print(datetime.now(timezone.utc).isoformat(), flush=True)
    dst.mkdir(exist_ok=True, parents=True)
    names = (cxr / "IMAGE_FILENAMES").read_text().splitlines()
    if len(names) != len(set(names)):
        raise ValueError("Repeated path")
    archives = {}
    for z in sorted((cxr / "files").glob("p??.zip")):
        with zipfile.ZipFile(z) as arch:
            for i in arch.infolist():
                if i.filename.endswith(".jpg"):
                    key = "files/" + i.filename
                    if key in archives:
                        raise ValueError("Duplicate entry")
                    archives[key] = i.file_size
    print("inventory", len(names), len(archives), len(set(archives) - set(names)), flush=True)
    ct = Counter()
    with (dst / "file_audit.csv").open("x", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow("image_path image_bytes zip_bytes status".split())
        for j, key in enumerate(sorted(names), 1):
            if not re.fullmatch(r"files/p[0-9]{2}/p[0-9]+/s[0-9]+/[0-9A-Za-z-]+\.jpg", key):
                raise ValueError("Invalid path")
            path = cxr / key
            z = archives.get(key)
            try:
                actual = path.stat().st_size if path.is_file() else 0
                state = (
                    "missing_or_empty"
                    if not actual
                    else "size_mismatch"
                    if z is not None and z != actual
                    else "listed_only"
                    if z is None
                    else "size_ok"
                )
            except FileNotFoundError:
                actual = 0
                state = "missing_or_empty"
            w.writerow([key, actual, z, state])
            ct[state] += 1
            if j % 100000 == 0:
                print(j, dict(ct), flush=True)
    print("image checks", ct, flush=True)
    print(datetime.now(timezone.utc).isoformat())


def path_for(p, s):
    return f"files/p{p[:2]}/p{p}/s{s}.txt"


def reports(cxr, out):
    print(datetime.now(timezone.utc).isoformat(), flush=True)
    unique = set()
    for r in rows(cxr / "mimic-cxr-2.0.0-metadata.csv"):
        p, s = r["subject_id"], r["study_id"]
        if not p.isdecimal() or not s.isdecimal():
            raise ValueError("Invalid source ID")
        unique.add((p, s))
    if len({s for p, s in unique}) != len(unique):
        raise ValueError("Study has two subjects")
    ct = Counter()
    with (out / "reports.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for j, (p, s) in enumerate(sorted(unique), 1):
            src = path_for(p, s)
            try:
                raw = (cxr / src).read_bytes()
            except FileNotFoundError:
                raw = None
            except OSError:
                raise ValueError("Cannot read source report") from None
            try:
                text = raw.decode("utf-8-sig") if raw else ""
            except UnicodeDecodeError:
                text = None
            state = (
                "missing"
                if raw is None
                else "encoding_error"
                if text is None
                else "empty"
                if not text.strip()
                else "study_path"
            )
            ct[state] += 1
            digest = hashlib.sha256(raw).hexdigest() if raw is not None else ""
            flag = int(bool(re.search(r"\b(FINDINGS|IMPRESSION)\s*:", text or "", re.I)))
            ct["heading_present"] += flag
            data = dict(
                subject_id=p,
                study_id=s,
                report_path=src,
                report_status=state,
                report_sha256=digest,
                has_standard_heading=flag,
                report_text=text or "",
            )
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
            if j % 50000 == 0:
                print(j, dict(ct), flush=True)
    print("report checks", dict(ct), datetime.now(timezone.utc).isoformat())
