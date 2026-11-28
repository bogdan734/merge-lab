from pathlib import Path

import torch

DATA_DIR = Path("data")
TEXT_SOURCES = {
    "en": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train"),
    # the 71 MB test file; the train files are 4.8 GB each and stream slowly
    "uk": ("HuggingFaceFW/fineweb-2", "ukr_Cyrl", "test"),
}


def text(lang: str, n_bytes: int) -> str:
    """The first n_bytes of a public corpus, cached in data/<lang>.txt."""
    path = DATA_DIR / f"{lang}.txt"
    if not path.exists():
        from datasets import load_dataset

        name, config, split = TEXT_SOURCES[lang]
        chunks, total = [], 0
        for row in load_dataset(name, config, split=split, streaming=True):
            chunks.append(row["text"].strip() + "\n\n")
            total += len(chunks[-1].encode("utf-8"))
            if total >= n_bytes:
                break
        DATA_DIR.mkdir(exist_ok=True)
        path.write_text("".join(chunks))
    return path.read_text()


def gsm8k(split: str) -> list[tuple[str, str]]:
    """(prompt, answer) pairs; the model is trained and scored on the answer only."""
    from datasets import load_dataset

    rows = load_dataset("openai/gsm8k", "main", split=split)
    return [(f"Question: {r['question']}\nAnswer:", " " + r["answer"]) for r in rows]


def windows(ids: torch.Tensor, ctx: int, count: int, generator: torch.Generator) -> torch.Tensor:
    """count random windows of ctx tokens from a 1-D tensor of token ids."""
    starts = torch.randint(len(ids) - ctx, (count,), generator=generator)
    return torch.stack([ids[s : s + ctx] for s in starts])


def encode_pairs(tokenizer, pairs: list[tuple[str, str]], max_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Token ids and labels for each pair; prompt positions get label -100 so only the answer is scored."""
    encoded = []
    for prompt, answer in pairs:
        p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        a = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        ids = torch.tensor((p + a)[:max_len])
        labels = torch.tensor(([-100] * len(p) + a)[:max_len])
        encoded.append((ids, labels))
    return encoded


def pad(batch: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad a batch; returns input ids, attention mask and labels."""
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, : len(x)], labels[i, : len(y)], mask[i, : len(x)] = x, y, 1
    return ids, mask, labels
