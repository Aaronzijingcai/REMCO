"""Resolution-level Matryoshka supervision with own hard negatives."""

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn.functional as F

from .scoring import maxsim


def prefix_loss(queries, positives, negatives, budgets, temperature=0.03, chunk_size=16):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    offset = 0
    candidates = positives
    if dist.is_initialized():
        size = torch.tensor(len(positives), device=positives.device)
        sizes = [torch.zeros_like(size) for _ in range(dist.get_world_size())]
        dist.all_gather(sizes, size)
        if len({int(s) for s in sizes}) != 1:
            raise ValueError("Distributed batches must have equal sizes")
        candidates = torch.cat(dist_nn.all_gather(positives), 0)
        offset = dist.get_rank() * len(positives)
    labels = torch.arange(len(queries), device=queries.device) + offset
    losses = []
    for budget in budgets:
        scores = maxsim(queries, candidates[:, :budget], chunk_size)
        if negatives is not None:
            # negatives: [local queries, own negatives, target tokens, dimensions]
            own = torch.einsum("bqd,bntd->bnqt", queries, negatives[:, :, :budget]).amax(-1).sum(-1)
            scores = torch.cat((scores, own), 1)
        losses.append(F.cross_entropy(scores.float() / temperature, labels))
    return torch.stack(losses).mean(), torch.stack(losses).detach()
