import argparse
import json
import random
from collections.abc import Sequence
from itertools import product
from pathlib import Path

import torch

from mergelab.data import encode_pairs, gsm8k, pad, text, windows
from mergelab.merge import apply, dare, iso_c, task_vector, ties
from mergelab.train_eval import finetune, mean_loss, sequence_sums

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M"
SEED = 0
CTX = 256
BATCH = 8
STEPS = 800
PEAK_LR = 5e-5
WARMUP = 50
EVAL_ITEMS = 200
GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
TIES_DENSITY = (0.1, 0.2, 0.5)
TIES_SCALE = (0.5, 1.0, 1.5, 2.0)
DARE_DROP = 0.9
ISO_SCALE = (1.0, 1.5, 2.0, 3.0, 4.0)  # a flat spectrum shrinks the update about 2.5x here, so the scale goes above 1
RUNS = Path("runs")  # task vectors, 650 MB each, not committed
RESULTS = Path("results/results.json")


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m mergelab.experiments",
        description="Fine-tune two specialists, merge them several ways, write results/results.json.",
    ).parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    data = _datasets(tok)

    vectors = {}
    for name in ("math", "uk"):
        path = RUNS / f"{name}_vector.pt"
        if not path.exists():
            model.load_state_dict(base)
            finetune(model, data[f"{name}_train"], STEPS, PEAK_LR, WARMUP)
            RUNS.mkdir(exist_ok=True)
            torch.save(task_vector({k: v.detach().cpu() for k, v in model.state_dict().items()}, base), path)
        vectors[name] = torch.load(path)
    tm, tu = vectors["math"], vectors["uk"]

    def score(weights: dict[str, torch.Tensor], split: str) -> dict[str, float]:
        model.load_state_dict(weights)
        return {task: mean_loss(model, data[f"{task}_{split}"]) for task in ("math", "uk", "en")}

    dev_base = score(base, "dev")

    def gain(losses: dict[str, float]) -> float:
        """Mean relative loss reduction against the base on the two target tasks."""
        return sum((dev_base[t] - losses[t]) / dev_base[t] for t in ("math", "uk")) / 2

    grid = {}
    for lm, lu in product(GRID, GRID):
        grid[f"{lm},{lu}"] = score(apply(base, [tm, tu], [lm, lu]), "dev")
    best_ta = max(grid, key=lambda k: gain(grid[k]))
    ties_dev = {}
    for density, scale in product(TIES_DENSITY, TIES_SCALE):
        ties_dev[f"{density},{scale}"] = score(apply(base, [ties([tm, tu], density)], [scale]), "dev")
    best_ties = max(ties_dev, key=lambda k: gain(ties_dev[k]))
    iso = iso_c([tm, tu])
    iso_dev = {str(scale): score(apply(base, [iso], [scale]), "dev") for scale in ISO_SCALE}
    best_iso = float(max(iso_dev, key=lambda k: gain(iso_dev[k])))

    lm, lu = (float(x) for x in best_ta.split(","))
    density, scale = (float(x) for x in best_ties.split(","))
    gen = torch.Generator().manual_seed(SEED)
    candidates = {
        "base": base,
        "math specialist": apply(base, [tm], [1.0]),
        "uk specialist": apply(base, [tu], [1.0]),
        "average": apply(base, [tm, tu], [0.5, 0.5]),
        f"task arithmetic ({lm}, {lu})": apply(base, [tm, tu], [lm, lu]),
        f"TIES (density {density}, scale {scale})": apply(base, [ties([tm, tu], density)], [scale]),
        f"Iso-C (scale {best_iso})": apply(base, [iso], [best_iso]),
        f"DARE {DARE_DROP} + task arithmetic": apply(
            base, [dare(tm, DARE_DROP, gen), dare(tu, DARE_DROP, gen)], [lm, lu]
        ),
    }
    test, test_sums = {}, {}
    for name, weights in candidates.items():
        model.load_state_dict(weights)
        test_sums[name] = {task: sequence_sums(model, data[f"{task}_test"]) for task in ("math", "uk", "en")}
        test[name] = {task: sum(t for t, _ in sums) / sum(c for _, c in sums) for task, sums in test_sums[name].items()}
    result = {
        "dev_base": dev_base,
        "grid": grid,
        "ties_dev": ties_dev,
        "iso_dev": iso_dev,
        "test": test,
        "test_sums": test_sums,
    }
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=2))
    print(json.dumps(test, indent=2))
    return 0


def _datasets(tok) -> dict:
    """Train streams and fixed dev/test batches. GSM8K dev is the last 200 training problems,
    held out from fine-tuning; text dev and test windows come from disjoint halves of the held-out tail."""
    rng = random.Random(SEED)
    gen = torch.Generator().manual_seed(SEED)
    train_pairs = gsm8k("train")
    math_train = encode_pairs(tok, train_pairs[:-EVAL_ITEMS], CTX)
    math_dev = encode_pairs(tok, train_pairs[-EVAL_ITEMS:], CTX)
    math_test = encode_pairs(tok, gsm8k("test")[:EVAL_ITEMS], CTX)

    def batches(items):
        return [pad(items[i : i + BATCH], tok.pad_token_id or 0) for i in range(0, len(items), BATCH)]

    def text_batches(ids):
        w = windows(ids, CTX, EVAL_ITEMS // 2, gen)
        return batches([(row, row) for row in w])

    uk_ids = torch.tensor(tok(text("uk", 12_000_000))["input_ids"])
    en_ids = torch.tensor(tok(text("en", 2_000_000))["input_ids"])
    uk_cut, uk_mid = int(len(uk_ids) * 0.9), int(len(uk_ids) * 0.95)
    en_mid = len(en_ids) // 2

    def next_math():
        return pad(rng.sample(math_train, BATCH), tok.pad_token_id or 0)

    def next_uk():
        w = windows(uk_ids[:uk_cut], CTX, BATCH, gen)
        return w, torch.ones_like(w), w.clone()

    return {
        "math_train": next_math,
        "uk_train": next_uk,
        "math_dev": batches(math_dev),
        "math_test": batches(math_test),
        "uk_dev": text_batches(uk_ids[uk_cut:uk_mid]),
        "uk_test": text_batches(uk_ids[uk_mid:]),
        "en_dev": text_batches(en_ids[:en_mid]),
        "en_test": text_batches(en_ids[en_mid:]),
    }


if __name__ == "__main__":
    raise SystemExit(main())
