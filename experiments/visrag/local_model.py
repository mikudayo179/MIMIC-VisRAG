"""Only execute pinned upstream files verified locally before opening the training data."""

import hashlib
import os
import runpy
import subprocess
import sys
import time
import zipfile
from hashlib import sha1
from importlib.metadata import version
from unittest.mock import patch

import numpy as np
from support import SEED, check, sha

COMMIT = "56f9785bf8385bce0c220f19ba7c82ddddc89ba0"
REV = "95ef596df871b606167cb7e4b7215caf1bfdf761"
NAMES = ["cat.jpeg", "dog.jpg"]
DEMO_HASH = "c796de7c0be11eb72a2a676ab5490bd6b244f77d939957ad45749d8fea4552ed"
TIMM_HASH = "575212d9d5f428568d2abbe9279b47768e8dbfa13e870e55ea7b67e20c30df39"
IMAGES = [
    "c5d1f9cb33fa142710f690ff8642006fdcde5519016a7d5cc5344eae5388d60e",
    "3289aea70b9dc45b213a00719ec0c6e8a637b37cba8c220290db02352c17fee1",
]
WEIGHTS = {
    "config.json": "93a56ca6d8fe12b3ebf1604e62a877550c7bf2cd264e2d8b0a2540b569cd468d",
    "configuration_minicpm.py": "b0bd7eff3b8768c78dd6f7187311c83a569022d08d033c3cdc80fadbbbe4ec7a",
    "model-00001-of-00002.safetensors": "2f2f1f0b353cd125705111c0363dd45baa26a586972152b2d55858bb7e8e53a2",
    "model-00002-of-00002.safetensors": "85c5084077ee3ac7d0bae9bd746f78364ade0299b4fd074e245988e5e9b407f5",
    "model.safetensors.index.json": "340e8939dccc4994b15adbb7a50df6dcbc7889be3c36472169116a03e8e82230",
    "modeling_minicpm.py": "db23d74eefcbab591d12a43eb7b3bd2ed1756b8bdcddb21221e487a46f980c0b",
    "modeling_minicpmv.py": "a9da21e2e046b303bc5db429af42b46a9928b0a63cfca365f890c02c2a608dad",
    "modeling_visrag_ret.py": "3b15efe4ff0dfe80f7f281b92fe50ee3d6bf2e441a7626a15dbb52cd7e2bc3e3",
    "resampler.py": "ca6f243d446a8d8cbe778771e5f7279a0f2fb1adfef49aa0922bdba5d59e0905",
    "special_tokens_map.json": "bd2f925a3c481721eb93692d3e46a41d356cc2abfd14bd679e26cbab392f5137",
    "tokenizer.json": "a513da24a7a05dfadce52d046aae90749ba60135c85629527fe7c75ef09f785b",
    "tokenizer.model": "b046f377b2f09a90623a46611bd5d23cb76ac89ca7804a372408f37aff7b96a0",
    "tokenizer.py": "898912209e5d5c462d82217bc9da9fc194b311bb9d79ab2f05d45c4feb629be2",
    "tokenizer_config.json": "4a21e3afed69016075548358c34f030254e1b1cd4ab36a1356cb9393210efcfc",
}


def timm_archive(up, work):
    commit = COMMIT
    tree = subprocess.check_output(
        ["git", "-C", str(up), "ls-tree", "-r", commit + ":timm_modified", "timm", "LICENSE"],
        text=True,
    )
    archive = work / "timm_modified.zip"
    with zipfile.ZipFile(archive, "x") as z:
        for line in tree.splitlines():
            header, rel = line.split("\t", 1)
            if rel != "LICENSE" and not rel.endswith(".py"):
                continue
            src = up / "timm_modified" / rel
            data = src.read_bytes()
            for candidate in [data, data.replace(b"\r\n", b"\n")]:
                if (
                    sha1(f"blob {len(candidate)}\0".encode() + candidate).hexdigest()
                    == header.split()[-1]
                ):
                    z.writestr(zipfile.ZipInfo(rel), candidate)
                    break
            else:
                raise ValueError("Git blob mismatch: " + rel)
    check(sha(archive) == TIMM_HASH, "upstream timm code")
    return archive


def load_encoder(work, model, upstream):
    for n, d in WEIGHTS.items():
        check(sha(model / n) == d, "unexpected model file: " + n)
    for p in model.iterdir():
        if p.is_file() and p.suffix.lower() in (".py", ".json", ".safetensors", ".bin", ".pt"):
            check(p.name in WEIGHTS, "unreviewed model file")
    demo_path = upstream / "visrag_scripts/demo/retriever/demo.py"
    check(
        hashlib.sha256(demo_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == DEMO_HASH,
        "upstream demo",
    )
    for name, d in zip(NAMES, IMAGES):
        check(sha(demo_path.parent / "test_image" / name) == d, "example image")
    os.environ.update(
        HF_MODULES_CACHE=str(work / "modules"),
        HF_HOME=str(work / "hf"),
        TORCH_HOME=str(work / "torch"),
        GIT_NO_LAZY_FETCH="1",
    )
    sys.path.insert(0, str(timm_archive(upstream, work)))
    # SentencePiece 0.2.0 for Windows expects an ASCII relative path.
    os.chdir(model.parent)
    folder = "./" + model.name
    import timm
    import torch
    from transformers import AutoModel, AutoTokenizer

    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "GPU required")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    pretrained = AutoModel.from_pretrained
    tokenizer = AutoTokenizer.from_pretrained

    def local_tokenizer(name, **kw):
        check(name == "openbmb/VisRAG", "model alias")
        return tokenizer(folder, local_files_only=True, **kw)

    def local_model(name, **kw):
        check(name == "openbmb/VisRAG", "model alias")
        model, info = pretrained(
            folder, local_files_only=True, use_safetensors=True, output_loading_info=True, **kw
        )
        check(not any(info.values()), "checkpoint mismatch")
        return model

    # Run the unchanged public demo without calling its run.py (which overwrites its latest summary).
    with (
        patch.object(AutoTokenizer, "from_pretrained", new=local_tokenizer),
        patch.object(AutoModel, "from_pretrained", new=local_model),
    ):
        demo = runpy.run_path(str(demo_path), run_name="__main__")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    public_check = np.asarray([0.25696367025375366, 0.3387610912322998])
    error = float(np.max(np.abs(public_check - demo["scores"][0])))
    check(
        error < 1e-3 and not demo["model"].training and demo["model"].dtype == torch.bfloat16,
        "public control mismatch",
    )
    deps = {
        k: version(k)
        for k in (
            "torch",
            "torchvision",
            "numpy",
            "Pillow",
            "transformers",
            "sentencepiece",
            "safetensors",
            "accelerate",
        )
    }
    info = {
        "revision": REV,
        "alias": demo["model_name_or_path"],
        "model_id": "openbmb/VisRAG-Ret",
        "gpu": torch.cuda.get_device_name(),
        "dtype": str(demo["model"].dtype),
        "cuda": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
            text=True,
        ).strip(),
        "python": sys.version.split()[0],
        "timm": timm.__version__,
        "packages": deps,
        "frozen": True,
        "demo_commit": COMMIT,
        "demo_sha256": sha(demo_path),
        "model_files_verified": len(WEIGHTS),
        "demo_control": demo["scores"].tolist()[0],
        "max_abs_demo_error": error,
        "load_plus_control_s": elapsed,
        "prefix": demo["INSTRUCTION"],
        "model_sha256": WEIGHTS,
    }
    return demo["encode"], demo["tokenizer"], info
