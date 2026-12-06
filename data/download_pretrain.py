"""Download RainPocket pretraining text, following MiniCPM §6 / Figure 11.

Run with --plan for the offline recipe. Budget counts UTF-8 text before JSON
escaping, in decimal GB. JSONL framing and filesystem caches take extra space.
Stable/decay split (98/2) approximates the paper's 1T / 20B token schedule
in bytes. Tokenize and mix by token count when preparing actual training.
Decay uses public Wikipedia and UltraChat in place of the private data.
"""

import argparse
from decimal import Decimal
import fnmatch
import gzip
from io import TextIOWrapper
import json
import os
from pathlib import Path


OLMO = ("allenai/olmo-mix-1124", "99ee6aaace88779d1ef099d36251b91101c1679b")
# name, pinned repository, train shard glob, stable and decay shares (per mille).
SOURCES = [
    ("zh", ("openbmb/Ultra-FineWeb", "02c85641e3d19a854be2e09139c25adaa9518063"),
     "data/ultrafineweb_zh/*.parquet", 250, 146),
    ("dolma", ("allenai/dolma", "7f48140530a023e9ea4c5cfb141160922727d4d3"),
     "urls/v1_7.txt", 240, 157),
    ("c4", ("allenai/c4", "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"),
     "en/c4-train.*.json.gz", 150, 95),
    ("pile", ("monology/pile-uncopyrighted", "3be90335b66f24456a5d6659d9c8d208c0357119"),
     "train/*.jsonl.zst", 80, 51),
    ("code", OLMO, "data/starcoder/train/*.gz", 250, 196),
    ("math", OLMO, "data/open-web-math/train/*.gz", 10, 7),
    ("arxiv", OLMO, "data/arxiv/train/*.gz", 10, 7),
    ("pes2o", OLMO, "data/pes2o/train/*.gz", 10, 7),
    ("wiki_zh", ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"),
     "20231101.zh/train-*.parquet", 0, 150),
    ("ultrachat", ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a"),
     "data/train_sft-*.parquet", 0, 184),
]


def shard_urls(repo, revision, pattern):
    import requests
    from huggingface_hub import HfApi, hf_hub_url

    def url(filename):
        return hf_hub_url(repo, filename, revision=revision, repo_type="dataset")

    if repo == "allenai/dolma":
        response = requests.get(url(pattern), timeout=60)
        response.raise_for_status()
        return sorted(line.strip() for line in response.text.splitlines() if line.strip())
    files = [item.rfilename for item in HfApi().dataset_info(repo, revision=revision).siblings]
    urls = [url(name) for name in sorted(fnmatch.filter(files, pattern))]
    if not urls:
        raise ValueError(f"No training shards for {repo}: {pattern}")
    return urls


def read_rows(url):
    import aiohttp
    import fsspec

    parquet = url.endswith(".parquet")
    with fsspec.open(url, "rb", block_size=4 << 20 if parquet else 0,
                     client_kwargs={"trust_env": True, "timeout": aiohttp.ClientTimeout(
                         total=None, sock_connect=30, sock_read=120)}) as stream:
        if parquet:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(stream)
            fields = [key for key in ("text", "content", "messages") if key in pf.schema_arrow.names]
            if not fields:
                raise ValueError(f"No supported text column: {url}")
            for batch in pf.iter_batches(batch_size=32, columns=fields):
                yield from batch.to_pylist()
        else:
            if url.endswith(".zst"):
                import pyarrow as pa
                decoded = pa.CompressedInputStream(stream, "zstd")
            else:
                decoded = gzip.GzipFile(fileobj=stream)
            with TextIOWrapper(decoded, encoding="utf-8") as lines:
                for line in lines:
                    yield json.loads(line)


def document(row):
    if "messages" in row:
        return "\n\n".join(f"{m['role']}: {m['content']}" for m in row["messages"])
    for key in ("text", "content"):
        if isinstance(row.get(key), str):
            return row[key]
    raise ValueError(f"Missing text in columns {list(row)}")


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def download(folder, name, urls, target):
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f"{name}.state.json"
    output = folder / f"{name}.jsonl"
    state = dict(shard=0, row=0, text_bytes=0, file_bytes=0, documents=0, done=False)
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
    elif output.exists():
        raise ValueError(f"Output without matching checkpoint: {output}")
    else:
        atomic_json(checkpoint, state)
    with output.open("a+b") as handle:
        if handle.tell() < state["file_bytes"]:
            raise ValueError(f"Output shorter than checkpoint: {output}")
        handle.truncate(state["file_bytes"])
        handle.seek(0, 2)

        def save():
            handle.flush()
            os.fsync(handle.fileno())
            state["file_bytes"] = handle.tell()
            atomic_json(checkpoint, state)

        if state["done"]:
            return
        committed = state["file_bytes"]
        for i in range(state["shard"], len(urls)):
            start = state["row"]
            for row_number, row in enumerate(read_rows(urls[i]), 1):
                if row_number <= start:
                    continue
                text = document(row)
                size = len(text.encode("utf-8"))
                remaining = target - state["text_bytes"]
                if size > remaining and remaining <= 4096:
                    state["done"] = True
                    save()
                    return
                state["row"] = row_number
                if size > remaining or not text.strip():
                    continue
                handle.write((json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8"))
                state["text_bytes"] += size
                state["documents"] += 1
                if handle.tell() - committed >= 32 << 20:
                    save()
                    committed = state["file_bytes"]
                    print(f"{name}: {state['text_bytes']:,} / {target:,} bytes", flush=True)
                if state["text_bytes"] == target:
                    state["done"] = True
                    save()
                    return
            state.update(shard=i + 1, row=0)
            save()
        raise RuntimeError(f"{name} exhausted at {state['text_bytes']:,} of {target:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-gb", type=Decimal, default=Decimal(80))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "pretrain")
    parser.add_argument("--plan", action="store_true", help="print byte budgets without downloading")
    parser.add_argument("--stage", choices=["stable", "decay"])
    parser.add_argument("--source", choices=[s[0] for s in SOURCES])
    args = parser.parse_args()
    if not args.budget_gb.is_finite() or args.budget_gb <= 0:
        parser.error("budget must be positive and finite")
    total = int(args.budget_gb * 10**9)
    stable = total * 98 // 100
    jobs = []
    for phase, budget, index in [("stable", stable, 3), ("decay", total - stable, 4)]:
        assert sum(s[index] for s in SOURCES) == 1000
        for source in SOURCES:
            name, repo, pattern = source[:3]
            quota = budget * source[index] // 1000
            if quota and args.stage in (None, phase) and args.source in (None, name):
                jobs.append((phase, name, repo, pattern, quota))
                print(f"{phase:6} {name:10} {quota:>16,} bytes  {repo[0]}", flush=True)
    if args.plan:
        return
    if not jobs:
        parser.error("selection has no allocated budget")
    from filelock import FileLock
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".download.lock"), timeout=0):
        manifest = args.output / "recipe.json"
        recipe = json.loads(json.dumps(dict(version=1, budget_bytes=total, sources=SOURCES)))
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != recipe:
            parser.error("output belongs to another recipe or budget; choose another --output")
        atomic_json(manifest, recipe)
        for phase, name, repo, pattern, quota in jobs:
            urls = shard_urls(*repo, pattern)
            if phase == "decay":
                urls.reverse()
            download(args.output / phase, name, urls, quota)


if __name__ == "__main__":
    main()
