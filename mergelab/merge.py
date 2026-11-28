from collections.abc import Sequence

import torch

StateDict = dict[str, torch.Tensor]


def task_vector(tuned: StateDict, base: StateDict) -> StateDict:
    """What fine-tuning changed: tuned minus base, per tensor (Ilharco et al., 2023)."""
    return {name: tuned[name] - base[name] for name in base}


def apply(base: StateDict, vectors: Sequence[StateDict], weights: Sequence[float]) -> StateDict:
    """base + sum of weight * vector. Plain averaging is weights 1/k; task arithmetic lets each weight vary."""
    merged = {name: tensor.clone() for name, tensor in base.items()}
    for vector, weight in zip(vectors, weights, strict=True):
        for name, delta in vector.items():
            merged[name] += weight * delta
    return merged


def ties(vectors: Sequence[StateDict], density: float) -> StateDict:
    """TIES (Yadav et al., 2023): keep the top `density` share of each vector by magnitude, elect a sign
    per entry from the sum of what is kept, and average only the entries that agree with it."""
    merged = {}
    for name in vectors[0]:
        stacked = torch.stack([_trim(v[name], density) for v in vectors])
        sign = torch.sign(stacked.sum(dim=0))
        agree = (torch.sign(stacked) == sign) & (stacked != 0)
        total = (stacked * agree).sum(dim=0)
        merged[name] = total / agree.sum(dim=0).clamp(min=1)
    return merged


def dare(vector: StateDict, drop: float, generator: torch.Generator) -> StateDict:
    """DARE (Yu et al., 2024): drop each entry with probability `drop` and rescale the rest by
    1 / (1 - drop), so the expected vector is unchanged."""
    result = {}
    for name, delta in vector.items():
        keep = torch.rand(delta.shape, generator=generator) >= drop
        result[name] = delta * keep.to(delta.device) / (1 - drop)
    return result


def iso_c(vectors: Sequence[StateDict]) -> StateDict:
    """Iso-C (Marczak et al., 2025): sum the task vectors, then give every matrix a flat spectrum by
    replacing its singular values with their mean, so no single direction dominates the merge.
    Vectors and norms are summed as in task arithmetic. Scale the result like any task vector."""
    merged = {}
    for name in vectors[0]:
        total = sum(v[name] for v in vectors)
        if total.ndim != 2:
            merged[name] = total
            continue
        u, s, vh = torch.linalg.svd(total.float(), full_matrices=False)
        if s.max() == 0:
            merged[name] = total
            continue
        keep = s > s.max() * 1e-6  # numerical rank
        merged[name] = (s[keep].mean() * u[:, keep] @ vh[keep]).to(total.dtype)
    return merged


def _trim(delta: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0:
        return delta
    k = max(1, round(delta.numel() * density))
    threshold = delta.abs().flatten().kthvalue(delta.numel() - k + 1).values
    return delta * (delta.abs() >= threshold)
