"""Query-to-document MaxSim and fixed S+G inference."""

import torch
import torch.nn.functional as F


def maxsim(queries, documents, chunk_size=16):
    return torch.cat(
        [torch.einsum("bqd,ctd->bcqt", queries, docs).amax(-1).sum(-1) for docs in documents.split(chunk_size)], dim=1
    )


@torch.inference_mode()
def spectral_queries(queries, strength=0.3, ridge=0.1):
    values = F.normalize(queries.float(), dim=-1)
    eigenvalues, basis = torch.linalg.eigh(values @ values.transpose(-1, -2))
    scales = ((eigenvalues.clamp_min(0) + ridge) / (1 + ridge)).pow(-strength / 2)
    result = F.normalize((basis * scales[:, None, :]) @ basis.transpose(-1, -2) @ values, dim=-1)
    return torch.where(result.norm(dim=-1, keepdim=True) > 1e-8, result, values)


@torch.inference_mode()
def group_documents(documents, groups, strength=0.05):
    transformed, start = [], 0
    for count in groups:
        current = documents[:, start : start + count].float()
        if transformed:
            current = F.normalize(current, dim=-1)
            anchors = torch.cat([F.normalize(g.mean(1, keepdim=True), dim=-1) for g in transformed], 1)
            current = F.normalize(
                current - strength * (current @ anchors.transpose(-1, -2) @ anchors) / len(transformed), dim=-1
            )
        transformed.append(current)
        start += count
    if start != documents.shape[1]:
        raise ValueError("Group sizes must cover every target token")
    return F.normalize(torch.cat(transformed, 1), dim=-1)
