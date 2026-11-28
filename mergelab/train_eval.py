import math
from collections.abc import Callable

import torch

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # input ids, attention mask, labels


def finetune(model, next_batch: Callable[[], Batch], steps: int, peak_lr: float, warmup: int) -> list[float]:
    """Full fine-tuning with AdamW, linear warm-up and cosine decay to zero. Returns the training losses."""
    model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.0)
    losses = []
    for step in range(steps):
        lr = peak_lr * min(1.0, (step + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in opt.param_groups:
            group["lr"] = lr
        ids, mask, labels = (t.to(DEVICE) for t in next_batch())
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return losses


def mean_loss(model, batches: list[Batch]) -> float:
    """Token-weighted mean cross-entropy over every labelled position in the batches."""
    sums = sequence_sums(model, batches)
    return sum(total for total, _ in sums) / sum(count for _, count in sums)


@torch.no_grad()
def sequence_sums(model, batches: list[Batch]) -> list[tuple[float, int]]:
    """Summed cross-entropy and number of labelled positions for every sequence, in batch order."""
    model.to(DEVICE).eval()
    out = []
    for ids, mask, labels in batches:
        ids, mask, labels = ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
        target = labels[:, 1:]
        losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction="none", ignore_index=-100)
        counts = (target != -100).sum(dim=1)
        out += zip(losses.sum(dim=1).tolist(), counts.tolist(), strict=True)
    return out
