"""One positive per row. Units for inference are people, not individual images."""

from collections import Counter
from itertools import permutations

import numpy as np


def rank_credit(scores):
    s = np.asarray(scores)
    if not (s.ndim == 2 and s.shape[0] == s.shape[1] >= 2 and np.isfinite(s).all()):
        raise ValueError("Invalid within-person score matrix")
    target = np.diag(s)[:, None]
    ahead = (s > target).sum(axis=1)
    tied = (s == target).sum(axis=1)
    r = np.arange(1, len(s) + 1)[None, :]
    return ((r > ahead[:, None]) & (r <= ahead[:, None] + tied[:, None])) / tied[:, None]


def measures(s):
    n = len(s)
    mass = rank_credit(s)
    rr = mass @ (1 / np.arange(1, n + 1))
    return np.column_stack(
        (mass[:, 0], rr, np.full(n, 1 / n), np.full(n, np.mean(1 / np.arange(1, n + 1))))
    )


def describe(x):
    a = np.asarray(x, dtype=float)
    return dict(
        mean=float(a.mean()),
        std=float(a.std()),
        p10=float(np.quantile(a, 0.10)),
        median=float(np.median(a)),
        p90=float(np.quantile(a, 0.90)),
    )


def total(blocks):
    if not blocks:
        return None
    m = [measures(s) for s in blocks]
    pooled = np.concatenate(m)
    t1, mrr, r1, rmrr = pooled.mean(axis=0)
    macro = np.stack([x.mean(axis=0) for x in m]).mean(axis=0)
    meaningful = [rank_credit(s)[:, :2].sum(axis=1) for s in blocks if len(s) > 2]
    recall = np.concatenate(meaningful) if meaningful else None
    return dict(
        n=len(blocks),
        queries=len(pooled),
        hits=float(pooled[:, 0].sum()),
        top1=float(t1),
        mrr=float(mrr),
        random_hits=len(blocks),
        random_top1=float(r1),
        random_mrr=float(rmrr),
        top1_gain=float(t1 - r1),
        person_top1=float(macro[0]),
        person_mrr=float(macro[1]),
        person_random_top1=float(macro[2]),
        person_random_mrr=float(macro[3]),
        recall2_n=len(recall) if meaningful else 0,
        recall2=float(recall.mean()) if meaningful else None,
        random_recall2=2 * len(meaningful) / len(recall) if meaningful else None,
    )


def distribution(blocks):
    pos, avg_neg, hard_neg, all_neg = [], [], [], []
    wrong_earlier = wrong_later = nonadjacent = ties = 0
    ranks = Counter()
    for s in blocks:
        n = len(s)
        neg = s[~np.eye(n, dtype=bool)].reshape(n, n - 1)
        pos.extend(s.diagonal())
        avg_neg.extend(neg.mean(axis=1))
        hard_neg.extend(neg.max(axis=1))
        all_neg.extend(neg.ravel())
        prob = rank_credit(s)
        for k in range(n):
            ranks[k + 1] += float(prob[:, k].sum())
        for i, row in enumerate(s):
            tops = np.where(row == row.max())[0]
            ties += int(len(tops) > 1)
            for j in tops:
                if j == i:
                    continue
                wrong_earlier += int(j < i) / len(tops)
                wrong_later += int(j > i) / len(tops)
                nonadjacent += int(abs(j - i) > 1) / len(tops)
    return {
        "positive": describe(pos),
        "all_negative": describe(all_neg),
        "n_negative": len(all_neg),
        "query_mean_negative": describe(avg_neg),
        "hardest_negative": describe(hard_neg),
        "positive_minus_hardest": describe(np.subtract(pos, hard_neg)),
        "positive_minus_mean_negative": describe(np.subtract(pos, avg_neg)),
        "rank_counts": dict(ranks),
        "earlier_errors": wrong_earlier,
        "later_errors": wrong_later,
        "nonadjacent_errors": nonadjacent,
        "top_ties": ties,
    }


def percentile(x):
    return [float(x) for x in np.quantile(x, [0.025, 0.975])]


def uncertainty(blocks, seed, reps=10000):
    """Preserve the design by resampling subjects within candidate size.
    The null permutes the reference mapping (all assignments equiprobable per patient).
    """
    rng = np.random.default_rng(seed)
    boot = np.zeros((reps, 4))
    perm_top = np.zeros(reps)
    null_mean = 0.0
    size = sum(map(len, blocks))
    for n in sorted(set(map(len, blocks))):
        bb = [b for b in blocks if len(b) == n]
        bypatient = np.stack([measures(b).sum(axis=0) for b in bb])
        ix = rng.integers(0, len(bb), size=(reps, len(bb)))
        boot += bypatient[ix].sum(axis=1)
        perms = np.asarray(list(permutations(range(n))))
        for s in bb:
            maximum = s == s.max(axis=1, keepdims=True)
            winner = maximum / maximum.sum(axis=1, keepdims=True)
            hits = winner[np.arange(n)[None, :], perms].sum(axis=1)
            null_mean += hits.mean()
            perm_top += rng.choice(hits, size=reps, replace=True)
    boot /= size
    observed = total(blocks)["hits"]
    return dict(
        reps=reps,
        seed=seed,
        bootstrap="percentile, patient clusters within candidate size",
        top1_ci95=percentile(boot[:, 0]),
        mrr_ci95=percentile(boot[:, 1]),
        gain_ci95=percentile(boot[:, 0] - boot[:, 2]),
        mrr_gain_ci95=percentile(boot[:, 1] - boot[:, 3]),
        null_expected_top1=float(null_mean / size),
        null_simulated_top1=float(perm_top.mean() / size),
        null_top1_ci95=percentile(perm_top / size),
        p_upper=float((1 + (perm_top >= observed - 1e-9).sum()) / (1 + reps)),
    )


def pair_diagnostics(first):
    if not first:
        return None
    both = neither = same = tied = 0
    diff = []
    for s in first:
        assert s.shape == (2, 2)
        diff.append((s[0, 0] + s[1, 1] - s[0, 1] - s[1, 0]) / 2)
        if np.any(s[:, 0] == s[:, 1]):
            tied += 1
        elif s[0].argmax() == s[1].argmax():
            same += 1
        elif s[0, 0] > s[0, 1]:
            both += 1
        else:
            neither += 1
    delta = np.array(diff)
    return {
        "results": total(first),
        "both_correct": both,
        "both_wrong": neither,
        "same_choice": same,
        "tie": tied,
        "one_to_one_correct": float(((delta > 0) + 0.5 * (delta == 0)).sum()),
        "one_to_one_accuracy": float(((delta > 0) + 0.5 * (delta == 0)).mean()),
        "previous_query_top1": float(np.mean([rank_credit(s)[0, 0] for s in first])),
        "current_query_top1": float(np.mean([rank_credit(s)[1, 0] for s in first])),
    }
