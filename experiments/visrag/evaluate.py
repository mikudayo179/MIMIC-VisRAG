"""Score the frozen draw and independently check all rankings with double precision."""

import hashlib
import itertools
from collections import Counter
from math import factorial, prod

import numpy as np
from metrics import distribution, pair_diagnostics, rank_credit, total, uncertainty
from support import SEED, check, read, sha


def get_blocks(root, n):
    selection = read(root / "selection.json")[:n]
    check(len(selection) == n and len({x["p"] for x in selection}) == n, "patient count")
    blocks, signatures, views, lengths, sizes = [], [], [], [], []
    h = hashlib.sha256()
    seen = set()
    errors = []
    for i, grp in enumerate(selection):
        f = root / "vectors" / f"block_{i:03}.npz"
        h.update(bytes.fromhex(sha(f)))
        with np.load(f, allow_pickle=False) as d:
            nvis = len(grp["visits"])
            check(
                [v["count"] for v in grp["visits"]] == d["counts"].tolist(), "wrong number of views"
            )
            check(nvis == len(set(v["h"] for v in grp["visits"])), "repeated visit")
            check(
                nvis == len(set(v["s"] for v in grp["visits"]))
                and all(v["p"] == grp["p"] for v in grp["visits"]),
                "wrong membership",
            )
            hashes = d["pixel_digests"].tolist()
            check(
                len(hashes) == len(set(hashes)) and not seen.intersection(hashes),
                "duplicate pixels",
            )
            seen.update(hashes)
            count = d["counts"].tolist()
            pics = d["images"].astype("float64")
            q = d["q"].astype("float64")
            s = d["scores"].astype("float64")
            check(pics.shape == (sum(count), 2304) and q.shape == (nvis, 2304), "shape")
            for a in [pics, q, d["study"]]:
                check(
                    np.isfinite(a).all()
                    and np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5, rtol=0),
                    "invalid embedding",
                )
            # Direct double precision cosine against the sums of a study's view vectors.
            pooled = np.stack([part.sum(axis=0) for part in np.split(pics, np.cumsum(count)[:-1])])
            pooled /= np.linalg.norm(pooled, axis=1)[:, None]
            recomputed = (q / np.linalg.norm(q, axis=1)[:, None]) @ pooled.T
            errors.append(float(np.max(np.abs(s - recomputed))))
            check(
                np.allclose(pooled, d["study"], rtol=0, atol=1e-6) and errors[-1] < 1e-6,
                "floating point mismatch",
            )
            check(
                np.array_equal(np.argsort(-recomputed, axis=1), np.argsort(-s, axis=1)),
                "rank changed",
            )
            blocks.append(s)
            views.extend(count)
            lengths.extend(d["tokens"].tolist())
            sizes.append(nvis)
            signatures.append(d["signatures"].tolist())
    check(
        max(lengths) <= 2048 and len(views) == len(lengths) and sum(views) == len(seen),
        "invalid token or image counts",
    )
    return (
        blocks,
        signatures,
        dict(
            people=len(blocks),
            queries=len(views),
            images=sum(views),
            view_counts=dict(Counter(views)),
            token_min=min(lengths),
            token_max=max(lengths),
            n_missing_view=sum(
                not v for sig in signatures for item in sig for v in item.split("|")
            ),
            distinct_pixels=len(seen),
            max_abs_cosine_error=max(errors),
            full_order_match=True,
            vector_bundle_digest=h.hexdigest(),
        ),
    )


def analysis(root, n):
    blocks, sig, qa = get_blocks(root, n)
    out = {
        "design_full": read(root / "design.json"),
        "qc": qa,
        "overall": total(blocks),
        "size": {},
        "diagnostics": distribution(blocks),
    }
    for k in sorted(set(map(len, blocks))):
        sub = [x for x in blocks if len(x) == k]
        out["size"][k] = total(sub)
        if n == 100:
            out["size"][k]["uncertainty"] = uncertainty(sub, SEED + k)
    if n == 100:
        out["uncertainty"] = uncertainty(blocks, SEED)
    fp = [x[:2, :2] for x in blocks]

    def known(pair):
        return all(a for s in pair for a in s.split("|"))

    same = [s for s, t in zip(fp, sig) if known(t[:2]) and t[0] == t[1]]
    different = [s for s, t in zip(fp, sig) if known(t[:2]) and t[0] != t[1]]
    missing = [s for s, t in zip(fp, sig) if not known(t[:2])]
    fn = pair_diagnostics(fp)
    fn["same_views"] = pair_diagnostics(same)
    fn["different_views"] = pair_diagnostics(different)
    fn["unknown_views_n"] = len(missing)
    fn["same_single_AP"] = pair_diagnostics([a for a, b in zip(fp, sig) if b[0] == b[1] == "AP"])
    if n == 100:
        fn["uncertainty"] = uncertainty(fp, SEED + 10)
    out["first_pair"] = fn
    out["same_all_views"] = total([x for x, t in zip(blocks, sig) if known(t) and len(set(t)) == 1])
    out["different_all_views"] = total(
        [x for x, t in zip(blocks, sig) if known(t) and len(set(t)) > 1]
    )
    check(
        abs(
            out["diagnostics"]["earlier_errors"]
            + out["diagnostics"]["later_errors"]
            + out["overall"]["hits"]
            - qa["queries"]
        )
        < 1e-8,
        "error counts",
    )
    check(abs(out["overall"]["random_top1"] - n / qa["queries"]) < 1e-8, "null calculation")
    if n == 100:
        check(
            abs(out["uncertainty"]["null_expected_top1"] - out["overall"]["random_top1"]) < 1e-10,
            "permutation expectation",
        )
    return out


def exact(blocks):
    # Exact conditional null by convolving independent subject-level assignment distributions.
    dist = [1]
    check(
        all((s == s.max(axis=1, keepdims=True)).sum() == len(s) for s in blocks),
        "ties not implemented here",
    )
    for s in blocks:
        n = len(s)
        winners = s.argmax(axis=1)
        hist = [0] * (n + 1)
        for assignment in itertools.permutations(range(n)):
            hist[sum(i == j for i, j in zip(assignment, winners))] += 1
        tmp = [0] * (len(dist) + n)
        for i, a in enumerate(dist):
            for j, b in enumerate(hist):
                tmp[i + j] += a * b
        dist = tmp
    check(sum(dist) == prod(factorial(len(s)) for s in blocks), "null mass")
    expected = sum(i * v for i, v in enumerate(dist)) / sum(dist)
    check(expected == len(blocks), "null mean")
    observed = int(total(blocks)["hits"])
    return dict(
        observed_hits=observed,
        expected_hits=expected,
        upper_exact=sum(dist[observed:]) / sum(dist),
        pmf_hits={i: v / sum(dist) for i, v in enumerate(dist) if v > 0},
    )


def contrast(blocks, controls):
    shifted = [s - c[None, :] for s, c in zip(blocks, controls)]
    fixed = [np.tile(c, (len(c), 1)) for c in controls]
    same = 0
    aligned = 0
    changed = better = worse = 0
    for s, ctrl, other in zip(blocks, controls, shifted):
        old = s[:2, :2].argmax(axis=1)
        if old[0] == old[1]:
            same += 1
            aligned += int(old[0] == ctrl[:2].argmax())
        changed += int((s.argmax(axis=1) != other.argmax(axis=1)).sum())
        x, y = rank_credit(s)[:, 0], rank_credit(other)[:, 0]
        better += int((y > x).sum())
        worse += int((y < x).sum())
    check(
        not any(np.count_nonzero(c == c.max()) > 1 or c[0] == c[1] for c in controls),
        "tied reference",
    )
    return {
        "reference_only": total(fixed),
        "shifted": total(shifted),
        "shared_choice_first_pair": same,
        "generic_agreement_on_shared": aligned,
        "shared_agreement_fraction": aligned / same,
        "changed_first_place": changed,
        "wrong_to_correct": better,
        "correct_to_wrong": worse,
        "agreement_all_queries": float(
            np.mean(
                np.concatenate([s.argmax(axis=1) == c.argmax() for s, c in zip(blocks, controls)])
            )
        ),
        "shifted_first_pair": pair_diagnostics([x[:2, :2] for x in shifted]),
    }
