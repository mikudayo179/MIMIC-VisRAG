"""Offline, frozen report-to-study retrieval within patients in the training partition."""

import argparse
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]
import continuity
import sample
from encode import compute_patient, vectors_ok
from evaluate import analysis, contrast, exact, get_blocks
from local_model import load_encoder
from pairs import train_pairs
from support import check, now, offline, read, sha, write


def prepare_directory(args):
    from build_cxr_encounter_corpus import isolate

    out = args.out
    for source in (args.model, args.upstream, REPO):
        check(
            not out.is_relative_to(source), "use a new output directory outside the repo and inputs"
        )
    isolate(out, args.corpus, args.cxr)
    if os.name == "nt":
        # Some Windows runtimes add explicit groups even on mkdir(mode=0o700).
        subprocess.run(
            ["icacls", str(out), "/remove:g", "*S-1-3-4", "*S-1-5-32-544"],
            check=True,
            capture_output=True,
        )
        acl = subprocess.check_output(["icacls", str(out), "/verify"])
        check(acl, "output ACL could not be verified")
    (out / "vectors").mkdir()


def run(args, progress):
    from importlib.metadata import version

    t0 = time.perf_counter()
    out = args.out

    def note(msg):
        line = now() + " " + msg
        print(line, file=progress, flush=True)
        with (out / "progress.log").open("a", encoding="utf8") as f:
            f.write(line + "\n")

    metadata = read(args.corpus / "run_manifest.json")
    for name in [
        "model_input/train.jsonl",
        "patient_index.csv",
        "encounter_index.csv",
        "image_index.csv",
        "study_encounter_link.csv",
        "review_sample.csv",
    ]:
        check(sha(args.corpus / name) == metadata["outputs"][name]["sha256"], "input digest")
    note("Verifying training pairs and generating the deterministic study selection.")
    pairs = train_pairs(args.corpus, args.pairs, out)
    design = sample.prepare(args.corpus, args.cxr, pairs, out)
    people = sample.hydrate(args.corpus, args.cxr, out)
    note(f"Selected {design['n_people']} people. Running the first {args.limit}.")
    if args.limit == 100:
        history = continuity.summarize(args.corpus, pairs)
        gaps = continuity.gaps(args.corpus, pairs)
        check(
            history["counts"]["any_intervening_image"] == gaps["counts"]["any"],
            "time spans disagree",
        )
        write(out / "continuity.json", dict(history=history, gaps=gaps))
    note("Verifying local weights and running upstream cat/dog control.")
    encode, tok, info = load_encoder(out, args.model, args.upstream)
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    times = Counter()
    seen = set()
    checkpoints = {4, 20, args.limit}
    checkpoint_time = 0
    for i, group in enumerate(people[: args.limit], 1):
        arrays, elapsed = compute_patient(group, encode, tok, info, seen, args.cxr)
        times.update(elapsed)
        with (out / "vectors" / f"block_{i - 1:03}.npz").open("xb") as f:
            np.savez(f, **arrays)
        if i % 10 == 0:
            note(f"Processed {i} people.")
        if i in checkpoints:
            mid = time.perf_counter()
            metrics = analysis(out, i)
            write(out / f"metrics_{i:03}.json", metrics)
            note(
                f"n={i}, queries={metrics['qc']['queries']}, Top-1={metrics['overall']['top1']:.4f}, random={metrics['overall']['random_top1']:.4f}"
            )
            checkpoint_time += time.perf_counter() - mid
    torch.cuda.synchronize()
    timing = dict(
        elapsed_inference_s=time.perf_counter() - start - checkpoint_time,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        components=dict(times),
    )
    if args.limit == 100:
        blocks, _, _ = get_blocks(out, 100)
        generic = encode([info["prefix"] + "Chest radiograph."])
        vectors_ok(generic, 1)
        controls = []
        for i in range(100):
            with np.load(out / "vectors" / f"block_{i:03}.npz", allow_pickle=False) as data:
                controls.append(data["study"].astype(float) @ generic[0].astype(float))
        permutation = exact(blocks) if not metrics["diagnostics"]["top_ties"] else None
        write(
            out / "diagnostics.json",
            dict(contrast=contrast(blocks, controls), exact_permutation=permutation),
        )
    run_log = dict(
        when=now(),
        model=info,
        timing=timing,
        elapsed_s=time.perf_counter() - t0,
        source_sha256={p.name: sha(p) for p in HERE.glob("*.py")},
        dependencies={k: version(k) for k in info["packages"]},
        selection_sha256=sha(out / "selection.json"),
    )
    write(out / "run.json", run_log)
    note("Completed. Keep the full output directory private.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ["corpus", "cxr", "model", "upstream", "out", "pairs"]:
        ap.add_argument("--" + arg, type=lambda s: Path(s).resolve(), required=arg != "pairs")
    ap.add_argument("--limit", type=int, choices=[4, 20, 100], default=100)
    args = ap.parse_args()
    offline()
    prepare_directory(args)
    stream = sys.stdout
    # Library output and local error messages can contain paths. Do not send them to shared logs.
    with (
        (args.out / "runtime.log").open("x", encoding="utf8") as f,
        redirect_stdout(f),
        redirect_stderr(f),
    ):
        try:
            run(args, stream)
        except Exception as exc:
            traceback.print_exc()
            print(type(exc).__name__ + ". Check runtime.log locally.", file=stream)
            sys.exit(1)


if __name__ == "__main__":
    main()
