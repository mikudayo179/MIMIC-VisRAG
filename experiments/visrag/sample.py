"""Patient-level stratified draw from the unmodified training split."""

import collections
import hashlib
import json
import random
import re
import unicodedata

from support import SEED, check, read, sha, write
from support import key_rows as rows

# Two admission endpoints per original pair. Later visits contribute only their first study.
BLOCK = (2, 3, 4, 2, 3, 2, 4, 2, 3, 2)
HEADER = re.compile(
    r"(?i)\b(FINDINGS(?:\s+AND\s+IMPRESSION)?|IMPRESSION(?:S)?|CONCLUSION|HISTORY|CLINICAL HISTORY|INDICATION|TECHNIQUE|EXAMINATION|EXAM|COMPARISON|REASON FOR EXAM|PROCEDURE|NOTIFICATION|COMMUNICATION|RECOMMENDATION(?:S)?|ADDENDUM|FINAL REPORT|WET READ|PRELIMINARY REPORT)\s*:"
)
ADMIN = re.compile(
    r"(?i)\b(?:MRN|medical record|accession|patient id|study id|dicom|subject id|hadm|film number|date of birth|dob|dictated by|signed by|electronically signed|dictation|phone|pager|fax|notified|communicated|discussed with|called to|dr[.]?\s|https?|www|filename|jpg|jpeg|dcm)\b|[@\\]|[A-Za-z]\d{5,}"
)
CAL = re.compile(
    r"(?i)\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b"
)
DATE = re.compile(
    r"(?i)(?:\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+)?\b\d+(?:\s*[:./-]\s*\d+)*(?:st|nd|rd|th)?(?:\s*(?:a[.]?m[.]?|p[.]?m[.]?|hrs?|hours?))?\b"
)
VOID = re.compile(
    r"(?i)\b(?:cancelled|canceled|entered in error|no (?:image|film)s? (?:were |are )?(?:obtained|available)|wrong patient|duplicate (?:report|exam)|non[- ]?diagnostic|not performed|please (?:refer|see)|see (?:above|below|separate)|report (?:is )?unavailable|no report|not available for review)\b"
)


def clean_report(raw):
    raw = unicodedata.normalize("NFKC", raw)
    matches = list(HEADER.finditer(raw))
    pieces = []
    for j, m in enumerate(matches):
        if m[1].upper().startswith(("FINDINGS", "IMPRESSION")):
            body = raw[m.end() : matches[j + 1].start() if j + 1 < len(matches) else None]
            # Exclude administrative/communication sentences even if the next heading was absent.
            for text in re.split(r"(?<=[.!?])\s+|\n\s*\n", body):
                if not ADMIN.search(" ".join(text.split())):
                    pieces.append(text)
    if not pieces:
        return "", "no_section"
    s = " ".join(" ".join(pieces).split())
    if VOID.search(s):
        return "", "invalid"
    s = re.sub(r"\[\*\*.*?\*\*\]|_{2,}|<[^>]*>", " ", s)
    s = DATE.sub(" ", s)
    # Retain the English modal "may" when it is not followed by a date.
    s = CAL.sub(lambda m: m[0] if m[0].lower() == "may" else " ", s)
    s = re.sub(r"(?i)\b\w*\d\w*\b", " ", s)
    s = re.sub(r"[^A-Za-z.,' -]", " ", s)
    s = re.sub(r"(?<![A-Za-z])-|-(?![A-Za-z])", " ", s)
    s = re.sub(r"\s+([.,])", r"\1", " ".join(s.split())).strip(" ,.-")
    if (
        not s
        or len(re.findall("[A-Za-z]+", s)) < 6
        or len(set(re.findall("[a-z]+", s.lower()))) < 4
    ):
        return "", "too_short"
    if re.search(r"[\d_/\\:@<>]", s) or ADMIN.search(s):
        return "", "identifier"
    return s, "ok"


def key(s):
    return hashlib.sha256(" ".join(re.findall("[a-z]+", s.lower())).encode()).hexdigest()


def chain(data):
    check(
        data[0]["first_pair_for_patient"] == "1"
        and sum(int(v["first_pair_for_patient"]) for v in data) == 1,
        "first pair",
    )
    first = data[0]
    group = [
        (first["prior_hadm_id"], first["prior_last_study_id"]),
        (first["current_hadm_id"], first["current_first_study_id"]),
    ]
    for row in data[1:]:
        if len(group) == 4 or group[-1][0] != row["prior_hadm_id"]:
            break
        group.append((row["current_hadm_id"], row["current_first_study_id"]))
    return group


def choose(groups, quota_blocks=10):
    rng = random.Random(SEED)
    selected = []
    buckets = {k: sorted(v) for k, v in groups.items()}
    for k in [2, 3, 4]:
        check(len(buckets[k]) >= quota_blocks * BLOCK.count(k), "not enough eligible patients")
        rng.shuffle(buckets[k])
    for k in BLOCK * quota_blocks:
        selected.append(buckets[k].pop())
    return selected


def prepare(corpus, cxr, pairs, out):
    import retrieval

    reviewed = {r["subject_id"] for r in rows(corpus / "review_sample.csv")}
    pair_rows = collections.defaultdict(list)
    for row in rows(pairs):
        check(row["split"] == "train" and row["time_tie"] == "0", "pair partition or time tie")
        pair_rows[row["subject_id"]].append(row)
    chains = {p: chain(v) for p, v in pair_rows.items()}
    needed = {sid for pairs in chains.values() for h, sid in pairs}
    check(len(needed) == sum(map(len, chains.values())), "overlapping study IDs")
    train = {r["subject_id"] for r in rows(corpus / "patient_index.csv") if r["split"] == "train"}
    check(set(chains) <= train, "not train")
    freq = collections.Counter()
    cleaning = collections.Counter()
    mapping = {}
    total = 0
    for ex, files in retrieval.read_examples(corpus / "model_input", cxr, "train"):
        total += 1
        clean, reason = clean_report(ex["report_text"])
        cleaning[reason] += 1
        qid = key(clean) if clean else ""
        if clean:
            freq[qid] += 1
        s = ex["study_id"]
        if s not in needed:
            continue
        check(
            ex["method"] == "inpatient"
            and ex["split"] == "train"
            and ex["subject_id"] in train
            and files,
            "bad input",
        )
        check(s not in mapping, "duplicate study")
        mapping[s] = {
            "p": ex["subject_id"],
            "h": ex["hadm_id"],
            "s": s,
            "t": ex["time_min"],
            "qid": qid,
            "reason": reason,
            "raw": ex["report_sha256"],
            "count": len(files),
        }
    check(set(mapping) == needed, "missing endpoint")
    eligible = collections.defaultdict(list)
    funnel = collections.defaultdict(collections.Counter)
    for p, group in chains.items():
        n = len(group)
        funnel[n]["source"] += 1
        samples = [mapping[s] for h, s in group]
        check(all(a["p"] == p and a["h"] == h for (h, s), a in zip(group, samples)), "ownership")
        check(
            len(set(h for h, s in group)) == n and len({x["raw"] for x in samples}) == n,
            "duplicate",
        )
        check(all(a["t"] < b["t"] for a, b in zip(samples, samples[1:])), "order")
        if p in reviewed:
            reason = "review_overlap"
        elif any(not x["qid"] for x in samples):
            reason = "invalid_query"
        elif any(freq[x["qid"]] != 1 for x in samples):
            reason = "duplicate_clean_query"
        else:
            reason = "eligible"
            eligible[n].append(p)
        funnel[n][reason] += 1
    selected = choose(eligible)
    planned = [{"p": p, "visits": [mapping[s] for h, s in chains[p]]} for p in selected]
    check(not set(selected) & reviewed and len(set(selected)) == len(selected), "patients reused")
    queries = [item for group in planned for item in group["visits"]]
    check(
        len(queries) == len({x["qid"] for x in queries}) == len({x["raw"] for x in queries}),
        "duplicated query",
    )
    summary = dict(
        seed=SEED,
        seen_train=total,
        pair_candidates=len(chains),
        query_filter_all_train=dict(cleaning),
        groups={k: dict(funnel[k]) for k in (2, 3, 4)},
        n_people=len(planned),
        n_studies=len(queries),
        n_images=sum(x["count"] for x in queries),
        groups_selected=dict(collections.Counter(len(v["visits"]) for v in planned)),
        n_review_overlap=len(set(selected) & reviewed),
        duplicates=0,
    )
    write(out / "selection.json", planned)
    write(out / "design.json", summary)
    return summary


def hydrate(corpus, cxr, out):
    """Validate selected rows against source metadata and the original native reports."""
    people = read(out / "selection.json")
    selected = {x["s"]: x for g in people for x in g["visits"]}
    studies = set()
    # The validated frozen sample limits this second pass to selected records.
    with (corpus / "model_input/train.jsonl").open(encoding="utf8") as f:
        for ex in map(json.loads, f):
            s = ex["study_id"]
            if s not in selected:
                continue
            x = selected[s]
            check(
                s not in studies
                and ex["subject_id"] == x["p"]
                and ex["hadm_id"] == x["h"]
                and ex["split"] == "train",
                "selected membership",
            )
            studies.add(s)
            rep = (cxr / ex["report_path"]).resolve()
            check(
                rep.is_relative_to(cxr) and sha(rep) == x["raw"] == ex["report_sha256"],
                "native report digest",
            )
            check(
                hashlib.sha256(ex["report_text"].encode()).hexdigest() == x["raw"]
                or hashlib.sha256(ex["report_text"].encode("utf-8-sig")).hexdigest() == x["raw"],
                "text digest",
            )
            query, reason = clean_report(ex["report_text"])
            check(query and key(query) == x["qid"] and reason == "ok", "query changed")
            x.update(query=query, paths=ex["image_paths"], images={})
    check(len(studies) == len(selected), "not found")
    for row in rows(corpus / "image_index.csv"):
        s = row["study_id"]
        if s not in selected:
            continue
        x = selected[s]
        check(
            row["subject_id"] == x["p"]
            and row["hadm_id"] == x["h"]
            and row["split"] == "train"
            and row["source_split"] == "train"
            and row["eligible"] == "1",
            "image split or owner",
        )
        p = row["image_path"]
        path = (cxr / p).resolve()
        check(
            p not in x["images"]
            and path.is_relative_to(cxr)
            and path.stat().st_size == int(row["image_bytes"]),
            "image size/location",
        )
        x["images"][p] = (
            row["ViewPosition"].upper().strip(),
            int(row["Columns"]),
            int(row["Rows"]),
        )
    for x in selected.values():
        check(
            len(x["images"]) == x["count"] == len(x["paths"])
            and set(x["images"]) == set(x["paths"]),
            "view set",
        )
    return people
