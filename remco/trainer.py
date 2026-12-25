"""Distributed LoRA training with resumable optimizer and data state."""

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from .checkpoint import load_model, save_model
from .config import ModelConfig, asset_path, load_settings, read_checkpoint_metadata
from .data import TrainingData, row_count, training_files
from .loss import prefix_loss
from .utils import move_to_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", "--config", dest="config_file", default="scripts/remco_448.yaml")
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="Root for every relative model, data and output path"
    )
    parser.add_argument("--resume", help="Relative checkpoint path")
    args = parser.parse_args(argv)
    settings = load_settings(asset_path(args.config_file, args.root))
    config = ModelConfig(**settings["model"])
    train = settings["training"]
    batch_size = int(train.get("batch_size", 20))
    accumulation = int(train.get("gradient_accumulation_steps", 1))
    seed = int(train.get("seed", 42))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if min(batch_size, accumulation, world_size) <= 0:
        raise ValueError("Batch and accumulation sizes must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU with BF16 support")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(seed)
    random.seed(seed)
    dataset_path = asset_path(train["dataset"], args.root)
    total_rows = row_count(training_files(dataset_path))
    total_steps = int(train.get("max_steps", 0)) or math.ceil(
        total_rows * float(train.get("epochs", 2)) / (batch_size * world_size * accumulation)
    )
    if total_steps <= 0:
        raise ValueError("Training must contain at least one optimizer step")
    resume = asset_path(args.resume, args.root) if args.resume else None
    if resume:
        saved = read_checkpoint_metadata(resume)
        if ModelConfig(**saved["model"]) != config:
            raise ValueError("Resume model configuration differs from the checkpoint")
        saved_train = dict(saved["training"])
        # Earlier presets did not record the input-count validation setting.
        if "expected_negatives" in train:
            saved_train.setdefault("expected_negatives", train["expected_negatives"])
        if saved_train != train:
            raise ValueError("Resume must use the original training configuration")
    model, processor = load_model(config, args.root, resume, trainable=True)
    model.to(device)
    model.get_base_model().language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train.get("learning_rate", 5e-5)),
        weight_decay=float(train.get("weight_decay", 0)),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(total_steps * float(train.get("warmup_ratio", 0.025))), total_steps
    )
    start_step = 0
    saved_rng = None
    if resume:
        state = torch.load(resume / "training_state.pt", map_location="cpu", weights_only=True)
        if state["world_size"] != world_size:
            raise ValueError("Resume requires the same distributed world size")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step = state["step"]
        saved_rng = state["rng"][rank]
    dataset = TrainingData(
        dataset_path,
        rank,
        world_size,
        seed,
        skip=start_step * batch_size * accumulation,
        buffer_size=int(train.get("shuffle_buffer", 128)),
        expected_negatives=train.get("expected_negatives"),
    )
    loader = iter(DataLoader(dataset, batch_size=batch_size, num_workers=0, collate_fn=list, drop_last=True))
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
    model.train()
    output = asset_path(train["output"], args.root)
    save_every = int(train.get("save_every", 500))
    if rank == 0:
        print(
            json.dumps(
                {
                    "stage": "training",
                    "rows": total_rows,
                    "world_size": world_size,
                    "start_step": start_step,
                    "total_steps": total_steps,
                    "budgets": config.budgets,
                }
            ),
            flush=True,
        )
    optimizer.zero_grad(set_to_none=True)
    # Restore RNG after DataLoader and DDP setup, which may consume randomness.
    if saved_rng is not None:
        torch.set_rng_state(saved_rng["cpu"])
        torch.cuda.set_rng_state(saved_rng["cuda"], device)
        random.setstate(saved_rng["python"])
    for step in range(start_step + 1, total_steps + 1):
        logged = []
        for micro in range(accumulation):
            examples = next(loader)
            counts = {len(example["negatives"]) for example in examples}
            if len(counts) != 1:
                raise ValueError("Every example in a batch must have the same negative count")
            negative_count = counts.pop()
            pages = [e["image"] for e in examples]
            pages += [page for e in examples for page in e["negatives"]]
            queries = move_to_device(processor.process_queries([e["query"] for e in examples]), device)
            documents = move_to_device(processor.process_images(pages), device)
            context = model.no_sync() if world_size > 1 and micro < accumulation - 1 else nullcontext()
            with context, torch.autocast("cuda", dtype=torch.bfloat16):
                query_vectors, document_vectors = model(query_batch=queries, document_batch=documents)
                negatives = (
                    document_vectors[batch_size:].reshape(
                        batch_size, negative_count, config.budgets[-1], config.embedding_dim
                    )
                    if negative_count
                    else None
                )
                loss, levels = prefix_loss(
                    query_vectors,
                    document_vectors[:batch_size],
                    negatives,
                    config.budgets,
                    float(train.get("temperature", 0.03)),
                    int(train.get("candidate_chunk_size", 16)),
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                (loss / accumulation).backward()
                logged.append(levels.float())
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(train.get("max_grad_norm", 1)), error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        level_losses = torch.stack(logged).mean(0)
        if world_size > 1:
            dist.all_reduce(level_losses)
            level_losses /= world_size
        if rank == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(level_losses.mean()),
                        "prefix_losses": level_losses.tolist(),
                        "gradient_norm": float(grad_norm),
                        "learning_rate": scheduler.get_last_lr()[0],
                        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
                    }
                ),
                flush=True,
            )
        if step == total_steps or (save_every > 0 and step % save_every == 0):
            rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device), "python": random.getstate()}
            all_rng = [None] * world_size
            if world_size > 1:
                dist.all_gather_object(all_rng, rng)
            else:
                all_rng = [rng]
            if rank == 0:
                path = output / f"checkpoint-{step}"
                raw = model.module if world_size > 1 else model
                save_model(raw, processor, path, config, train)
                torch.save(
                    {
                        "step": step,
                        "world_size": world_size,
                        "rng": all_rng,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                    },
                    path / "training_state.pt",
                )
            if world_size > 1:
                dist.barrier()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
