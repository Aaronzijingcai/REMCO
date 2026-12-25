"""Build REMCO's local training split from the two public Nomic exports."""

import argparse
import json
import random
import tempfile
from pathlib import Path

import pyarrow.parquet as pq


def records(directory, columns):
    paths = sorted((directory / "data").glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No data/*.parquet files under {directory}")
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
            yield from batch.to_pylist()


def page_key(row):
    return row["source"], row["image_filename"]


def sample_pairs(mined, seed):
    # Passage IDs span all five splits.
    pages = {}
    examples = []
    rng = random.Random(seed)
    columns = ["query", "source", "image_filename", "positive_passages", "negative_passages"]
    for row in records(mined, columns):
        positives = set(row["positive_passages"])
        if len(positives) != 1:
            raise ValueError("Expected one page ID for the query's source image")
        positive = next(iter(positives))
        if not isinstance(positive, int) or positive < 0:
            raise ValueError("Expected a non-negative integer passage ID")
        key = page_key(row)
        if pages.setdefault(key, positive) != positive:
            raise ValueError(f"Inconsistent passage IDs for {key}")
        pool = [i for i in dict.fromkeys(row["negative_passages"]) if i not in positives][:10]
        if not pool:
            raise ValueError(f"No eligible negative for {key}")
        examples.append((row["query"], positive, rng.choice(pool)))

    known = set(pages.values())
    if not examples or len(known) != len(pages):
        raise ValueError("Expected a nonempty one-to-one mapping between pages and IDs")
    if any(negative not in known for _, _, negative in examples):
        raise ValueError("Unknown negative passage ID. Check that all source splits are present.")
    return pages, examples


def prepare(mined, source, output, seed):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    pages, examples = sample_pairs(mined, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        images = stage / "images"
        images.mkdir()
        written = set()
        for row in records(source, ["source", "image_filename", "image"]):
            page = pages[page_key(row)]
            if page in written:
                continue
            data = row["image"]["bytes"]
            if not data:
                raise ValueError(f"Missing embedded image for page {page}")
            (images / f"{page}.img").write_bytes(data)
            written.add(page)
        if len(written) != len(pages):
            raise ValueError(f"Missing {len(pages) - len(written)} source images")
        with (stage / "train.jsonl").open("w", encoding="utf-8") as stream:
            for query, pos, neg in examples:
                record = {"query": query, "image": f"images/{pos}.img", "negative_images": [f"images/{neg}.img"]}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stage.rename(output)
    print(f"Prepared {len(examples)} pairs and {len(pages)} pages with seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mined", type=Path, default=Path("data/hard-negatives"))
    parser.add_argument("--source", type=Path, default=Path("data/colpali-by-source"))
    parser.add_argument("--output", type=Path, default=Path("data/train"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.mined, args.source, args.output, args.seed)


if __name__ == "__main__":
    main()
