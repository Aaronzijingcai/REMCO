"""Streaming exact retrieval on local BEIR-style visual benchmarks."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from .checkpoint import checkpoint_config, load_model
from .config import asset_path
from .data import benchmark_documents, benchmark_queries, image
from .scoring import group_documents, maxsim, spectral_queries
from .utils import move_to_device


def default_cutoff(dataset):
    """Use the V3 cutoff for a downloaded collection or one of its tasks."""
    if dataset.name.startswith("vidore_v3_") or "vidore-v3" in (dataset.name, dataset.parent.name):
        return 10
    return 5


def discounted_gain(grades, mode="linear"):
    if mode == "exponential":
        grades = (2**grade - 1 for grade in grades)
    elif mode != "linear":
        raise ValueError(f"Unknown NDCG gain: {mode}")
    return sum(gain / math.log2(i + 2) for i, gain in enumerate(grades))


@torch.inference_mode()
def evaluate(model, processor, config, dataset, args, device, *, index_dir=None):
    gain_mode = getattr(args, "ndcg_gain", "linear")
    queries, qrels = benchmark_queries(dataset)
    query_vectors = []
    for start in range(0, len(queries), args.query_batch_size):
        batch = processor.process_queries([q["query"] for q in queries[start : start + args.query_batch_size]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            query_vectors.append(model(**move_to_device(batch, device), is_query=True).cpu())
    raw_queries = torch.cat(query_vectors)
    if not torch.isfinite(raw_queries).all():
        raise FloatingPointError("Non-finite query embeddings")
    queries_sg = spectral_queries(raw_queries)
    budget = config.budgets[-1]
    scores = torch.empty((len(queries), 0))
    indices = torch.empty((len(queries), 0), dtype=torch.long)
    required = {doc for relevance in qrels.values() for doc in relevance}
    corpus_ids, pending = [], []

    def flush(batch):
        nonlocal scores, indices
        offset = len(corpus_ids)
        pages = [image(row["image"], dataset) for row in batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            encoded = model(**move_to_device(processor.process_images(pages), device), is_query=False)
        if not torch.isfinite(encoded).all():
            raise FloatingPointError("Non-finite document embeddings")
        documents = group_documents(encoded, config.target_groups)
        chunks = [maxsim(q.to(device), documents).float().cpu() for q in queries_sg.split(args.query_batch_size)]
        current = torch.cat(chunks)
        if not torch.isfinite(current).all():
            raise FloatingPointError("Non-finite retrieval scores")
        candidate_ids = torch.arange(offset, offset + len(batch)).expand(len(queries), -1)
        merged = torch.cat((scores, current), 1)
        merged_ids = torch.cat((indices, candidate_ids), 1)
        # Stable sorting gives corpus-order tie breaking.
        order = merged.argsort(dim=1, descending=True, stable=True)[:, : args.k]
        scores = merged.gather(1, order)
        indices = merged_ids.gather(1, order)
        corpus_ids.extend(str(row["corpus-id"]) for row in batch)
        if index_dir is not None:
            save_file(
                {"embeddings": documents.to(device="cpu", dtype=torch.bfloat16).contiguous()},
                index_dir / f"shard_{offset:08d}.safetensors",
                metadata={"corpus_ids": json.dumps(corpus_ids[offset:])},
            )

    for row in benchmark_documents(dataset, required):
        pending.append(row)
        if len(pending) == args.document_batch_size:
            flush(pending)
            pending = []
    if pending:
        flush(pending)
    if not corpus_ids:
        raise ValueError("The corpus contains no documents")
    ndcg, reciprocal, recall = [], [], []
    for position, row in enumerate(queries):
        relevance = qrels[str(row["query-id"])]
        ranked = [corpus_ids[i] for i in indices[position].tolist()]
        gains = [relevance.get(key, 0) for key in ranked]
        ideal = sorted(relevance.values(), reverse=True)[: args.k]
        ndcg.append(discounted_gain(gains, gain_mode) / discounted_gain(ideal, gain_mode))
        reciprocal.append(next((1 / (i + 1) for i, gain in enumerate(gains) if gain > 0), 0))
        recall.append(sum(key in relevance for key in ranked) / len(relevance))
    return {
        "queries": len(queries),
        "passages": len(corpus_ids),
        "limited": False,
        "query_tokens": config.query_tokens,
        "target_budgets": (budget,),
        "embedding_dim": config.embedding_dim,
        "ndcg_gain": gain_mode,
        "metrics": {
            f"sg_{budget}": {
                f"ndcg@{args.k}": sum(ndcg) / len(ndcg),
                f"mrr@{args.k}": sum(reciprocal) / len(reciprocal),
                f"recall@{args.k}": sum(recall) / len(recall),
            }
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True, help="One BEIR dataset, or a directory of BEIR datasets")
    parser.add_argument("--base-model", help="Override with a relative local backbone path")
    parser.add_argument("--output", default="outputs/evaluation.json")
    parser.add_argument("--index-dir", help="Optionally export BF16 document embeddings by dataset under --root")
    parser.add_argument("--query-batch-size", type=int, default=8)
    parser.add_argument("--document-batch-size", type=int, default=1)
    parser.add_argument("--k", type=int, help="Ranking cutoff (10 for downloaded ViDoRe V3, 5 otherwise)")
    parser.add_argument("--ndcg-gain", choices=("linear", "exponential"), default="linear")
    args = parser.parse_args(argv)
    dataset = asset_path(args.dataset, args.root)
    if min(args.query_batch_size, args.document_batch_size) <= 0 or (args.k is not None and args.k <= 0):
        raise ValueError("Batch sizes and k must be positive")
    checkpoint = asset_path(args.checkpoint, args.root)
    config = checkpoint_config(checkpoint)
    if args.base_model:
        config.model = args.base_model
    device = torch.device("cuda")
    model, processor = load_model(config, args.root, checkpoint)
    model.to(device).eval()
    datasets = (
        [dataset]
        if (dataset / "queries").exists()
        else sorted(p for p in dataset.iterdir() if (p / "queries").exists())
    )
    if not datasets:
        raise FileNotFoundError("No BEIR datasets found")
    index_root = asset_path(args.index_dir, args.root) if args.index_dir else None
    if index_root is not None:
        index_root.mkdir(parents=True, exist_ok=True)
        for path in datasets:
            target = index_root / (path.name or path.resolve().name)
            if target.exists():
                raise FileExistsError(f"Index already exists: {target}")
    results = {}
    for path in datasets:
        task = argparse.Namespace(**vars(args))
        if task.k is None:
            task.k = default_cutoff(path)
        if index_root is None:
            results[path.name] = evaluate(model, processor, config, path, task, device)
        else:
            with TemporaryDirectory(dir=index_root) as tmp:
                results[path.name] = evaluate(model, processor, config, path, task, device, index_dir=Path(tmp))
                Path(tmp).rename(index_root / (path.name or path.resolve().name))
        print(json.dumps({"dataset": path.name, **results[path.name]}), flush=True)
    output = asset_path(args.output, args.root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"checkpoint": args.checkpoint, "datasets": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
