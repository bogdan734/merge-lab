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


@torch.no_grad()
def mean_loss(model, batches: list[Batch]) -> float:
    """Token-weighted mean cross-entropy over every labelled position in the batches."""
    model.to(DEVICE).eval()
    total, count = 0.0, 0
    for ids, mask, labels in batches:
        ids, mask, labels = ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
        target = labels[:, 1:]
        losses = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
        counted = target.flatten() != -100
        total += losses[counted].sum().item()
        count += counted.sum().item()
    return total / count
