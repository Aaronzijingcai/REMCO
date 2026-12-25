"""Local JSONL/Parquet training data and BEIR-style evaluation data."""

import io
import json
import math
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from torch.utils.data import IterableDataset


def image(value, root):
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            with Image.open(io.BytesIO(value["bytes"])) as page:
                return page.convert("RGB").copy()
        value = value["path"]
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Image paths must stay within the dataset directory")
    with Image.open(root / path) as page:
        return page.convert("RGB").copy()


def rows(paths, columns=None):
    for path in paths:
        if path.suffix == ".jsonl":
            with path.open() as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
        else:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
                yield from batch.to_pylist()


def training_files(path):
    if path.is_file():
        return [path]
    files = sorted((path / "data").glob("train-*.parquet"))
    if not files:
        files = sorted(path.glob("*.parquet")) + sorted(path.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No training files in {path}")
    return files


def row_count(files):
    count = 0
    for path in files:
        if path.suffix == ".parquet":
            count += pq.read_metadata(path).num_rows
        else:
            with path.open() as stream:
                count += sum(1 for line in stream if line.strip())
    return count


class TrainingData(IterableDataset):
    """Deterministic rank sharding with a bounded shuffle buffer."""

    def __init__(self, path, rank, world_size, seed, skip=0, buffer_size=128, expected_negatives=None):
        self.files = training_files(path)
        self.root = path.parent if path.is_file() else path
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.skip, self.buffer_size = skip, buffer_size
        self.expected_negatives = expected_negatives
        if row_count(self.files) < world_size:
            raise ValueError("The training set must contain at least one row per rank")

    def __iter__(self):
        skipped, epoch = 0, 0
        while True:
            rng = random.Random(self.seed + epoch * 1009 + self.rank * 97)
            buffer = []

            def decode(row):
                negatives = row.get("negative_images") or []
                if self.expected_negatives is not None and len(negatives) != self.expected_negatives:
                    raise ValueError(
                        f"Expected {self.expected_negatives} hard negatives per query, got {len(negatives)}. "
                        "Check negative_images in the prepared training data."
                    )
                return {
                    "query": str(row["query"]),
                    "image": image(row["image"], self.root),
                    "negatives": [image(v, self.root) for v in negatives],
                }

            for index, row in enumerate(rows(self.files)):
                if index % self.world_size != self.rank:
                    continue
                buffer.append(row)
                if len(buffer) < self.buffer_size:
                    continue
                selected = buffer.pop(rng.randrange(len(buffer)))
                if skipped < self.skip:
                    skipped += 1
                else:
                    yield decode(selected)
            while buffer:
                selected = buffer.pop(rng.randrange(len(buffer)))
                if skipped < self.skip:
                    skipped += 1
                else:
                    yield decode(selected)
            epoch += 1


def part_rows(dataset, part, columns):
    paths = sorted((dataset / part).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"Missing {part} Parquet files in {dataset}")
    for path in paths:
        names = pq.ParquetFile(path).schema_arrow.names
        mapping = {}
        for column in columns:
            actual = next((c for c in (column, column.replace("-", "_")) if c in names), None)
            if actual is None:
                raise ValueError(f"Missing column {column} in {path}")
            mapping[column] = actual
        for row in rows([path], list(mapping.values())):
            yield {column: row[actual] for column, actual in mapping.items()}


def benchmark_queries(dataset):
    selected, seen = [], {}
    for row in part_rows(dataset, "queries", ["query-id", "query"]):
        key = str(row["query-id"])
        if key in seen:
            if row["query"] != seen[key]:
                raise ValueError(f"Conflicting query text for ID {key}")
            continue
        selected.append(row)
        seen[key] = row["query"]
    qrels = {key: {} for key in seen}
    for row in part_rows(dataset, "qrels", ["query-id", "corpus-id", "score"]):
        key = str(row["query-id"])
        if key not in qrels:
            continue
        grade = float(row["score"])
        if not math.isfinite(grade):
            raise ValueError(f"Non-finite relevance for query {key}")
        doc = str(row["corpus-id"])
        if doc in qrels[key] and qrels[key][doc] != grade:
            raise ValueError(f"Conflicting relevance for query {key}, document {doc}")
        qrels[key][doc] = grade
    qrels = {q: {doc: score for doc, score in rels.items() if score > 0} for q, rels in qrels.items()}
    if not selected or any(not q for q in qrels.values()):
        raise ValueError("Every selected query must have positive relevance judgments")
    return selected, qrels


def benchmark_documents(dataset, required):
    """Select in corpus order. Use judgments only to validate complete runs."""
    seen = set()
    for row in part_rows(dataset, "corpus", ["corpus-id", "image"]):
        key = str(row["corpus-id"])
        if key in seen:
            continue
        seen.add(key)
        yield row
    missing = required - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} relevant corpus documents")
