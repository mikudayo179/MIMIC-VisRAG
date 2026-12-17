"""Extract each view separately. Aggregate at study level, then rank within patient."""

import hashlib
import time

import numpy as np
from PIL import Image
from support import SEED, check


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    check(np.all(norm > 1e-9), "zero aggregate")
    return x / norm


def vectors_ok(x, n):
    check(
        x.shape == (n, 2304)
        and np.isfinite(x).all()
        and np.allclose(np.linalg.norm(x, axis=1), 1.0, rtol=0, atol=1e-5),
        "invalid vectors",
    )


def compute_patient(group, encode, tok, info, seen, cxr):
    # Internal order is chronological. Permute the candidate columns before scoring.
    qs, views, counts, sigs, pixels, token_counts, study_vectors = [], [], [], [], [], [], []
    timers = {"text_s": 0.0, "image_io_s": 0.0, "image_encode_s": 0.0, "pool_rank_s": 0.0}
    for x in group["visits"]:
        start = time.perf_counter()
        query = info["prefix"] + x["query"]
        token_counts.append(len(tok.encode(query)) + int(not tok.add_bos_token))
        check(1 < token_counts[-1] <= 2048, "query too long")
        # Same batch size for every item; no padding to other items, no patient metadata.
        vec = encode([query])
        vectors_ok(vec, 1)
        qs.append(vec[0])
        timers["text_s"] += time.perf_counter() - start
        ims = []
        signature = []
        for rel in x["paths"]:
            start = time.perf_counter()
            v, w, h = x["images"][rel]
            signature.append(v)
            with Image.open(cxr / rel) as raw:
                check(raw.size == (w, h), "dimensions")
                im = raw.convert("RGB")
            fingerprint = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            check(fingerprint not in seen, "duplicate decoded image")
            seen.add(fingerprint)
            pixels.append(fingerprint)
            timers["image_io_s"] += time.perf_counter() - start
            start = time.perf_counter()
            vec = encode([im])
            im.close()
            vectors_ok(vec, 1)
            ims.append(vec[0])
            timers["image_encode_s"] += time.perf_counter() - start
        start = time.perf_counter()
        sigs.append("|".join(sorted(signature)))
        counts.append(len(ims))
        views.extend(ims)
        study_vectors.append(unit(np.mean(ims, axis=0)))
        timers["pool_rank_s"] += time.perf_counter() - start
    q = np.stack(qs)
    d = np.stack(study_vectors)
    n = len(q)
    vectors_ok(d, n)
    start = time.perf_counter()
    perm = np.random.default_rng(SEED + len(seen)).permutation(n)
    scores = (q @ d[perm].T)[:, np.argsort(perm)]
    check(
        np.isfinite(scores).all() and np.allclose(scores, q @ d.T, rtol=0, atol=1e-6),
        "score invariance",
    )
    timers["pool_rank_s"] += time.perf_counter() - start
    return dict(
        q=q,
        images=np.stack(views),
        counts=counts,
        signatures=sigs,
        pixel_digests=pixels,
        study=d,
        scores=scores,
        tokens=token_counts,
    ), timers
