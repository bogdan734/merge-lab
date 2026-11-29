# merge-lab: can two fine-tuned models become one?

![Two specialists of SmolLM2-135M merged five ways](assets/card.png)

Fine-tune one small model twice, once on math word problems and once on Ukrainian text, then try to get both skills into a single set of weights without any further training. Five merging methods, each written from its paper in a few lines, tuned on a dev split and scored once on test, with a paired interval on every comparison.

## Quick start

```bash
pip install -r requirements.txt
python -m mergelab.experiments   # downloads SmolLM2-135M, GSM8K and two text slices; under an hour on an M3 Max (MPS)
python -m mergelab.plot          # redraws assets/grid.png and prints both tables
scripts/check                    # ruff and the tests
```

The two fine-tuning deltas are cached in `runs/` (650 MB each), so a second run only repeats the merging.

## Setup

- **Base**: [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M).
- **Specialists** ([`mergelab/train_eval.py`](mergelab/train_eval.py)): full fine-tuning for 800 steps, AdamW, peak learning rate 5e-5, batch of 8 sequences of up to 256 tokens. The math specialist trains on GSM8K and is scored on the answer only; the Ukrainian specialist trains on a slice of FineWeb-2.
- **Merges** ([`mergelab/merge.py`](mergelab/merge.py)), all built on task vectors (fine-tuned weights minus base):
  - average of the two models;
  - task arithmetic with a separate weight per vector, on a 7 × 7 grid from 0 to 1.5;
  - TIES: trim each vector to its largest entries, elect a sign per entry, average what agrees;
  - DARE: drop 90% of each vector at random and rescale the rest;
  - Iso-C: sum the vectors and flatten the spectrum of every matrix.
- **Selection**: every method picks its weights on dev (the last 200 GSM8K training problems and held-out Ukrainian windows) by the mean relative loss reduction on the two target tasks. Test is scored once: 200 GSM8K test problems, 100 Ukrainian windows, and 100 English windows that neither specialist trained on.

## Results

| Model | GSM8K answer loss | Ukrainian loss | English loss |
|---|---|---|---|
| base | 1.649 | 2.171 | 2.837 |
| math specialist | 0.670 (-59.4%) | 2.221 (+2.3%) | 2.912 (+2.6%) |
| uk specialist | 1.709 (+3.6%) | 1.800 (-17.1%) | 2.874 (+1.3%) |
| average | 0.859 (-47.9%) | 1.923 (-11.4%) | 2.864 (+1.0%) |
| task arithmetic (1.0, 1.0) | 0.683 (-58.6%) | 1.842 (-15.1%) | 2.965 (+4.5%) |
| TIES (density 0.5, scale 1.5) | 0.698 (-57.7%) | 1.878 (-13.5%) | 2.966 (+4.6%) |
| Iso-C (scale 3.0) | 0.711 (-56.9%) | 1.862 (-14.2%) | 2.949 (+4.0%) |
| DARE 0.9 + task arithmetic | 0.733 (-55.6%) | 2.053 (-5.4%) | 3.181 (+12.1%) |

Loss in nats per token, change against the base model in brackets.

| Against task arithmetic (1.0, 1.0) | GSM8K answers | Ukrainian text | English text |
|---|---|---|---|
| average | +23.2 to +28.5 | +3.9 to +4.9 | -3.6 to -3.2 |
| TIES (density 0.5, scale 1.5) | +1.9 to +2.6 | +1.8 to +2.1 | -0.0 to +0.1 |
| Iso-C (scale 3.0) | +3.3 to +4.9 | +0.6 to +1.6 | -0.8 to -0.3 |
| DARE 0.9 + task arithmetic | +6.4 to +8.1 | +10.7 to +12.2 | +6.8 to +7.8 |

Change of test loss in percent, 95% paired bootstrap interval over test sequences. Above zero means worse than task arithmetic.

![Dev loss change for every pair of task-arithmetic weights](assets/grid.png)

## What the intervals say

- **Adding both task vectors at full weight was the best merge.** One model keeps 99% of the math specialist's gain (0.683 against 0.670) and 88% of the Ukrainian specialist's (1.842 against 1.800).
- **TIES, Iso-C and DARE did not beat it.** On both target tasks every interval sits above zero: TIES is 1.9 to 2.6% worse on math and 1.8 to 2.1% worse on Ukrainian, Iso-C 3.3 to 4.9% and 0.6 to 1.6%, DARE 6.4 to 8.1% and 10.7 to 12.2%.
- **The grid shows why.** Math loss depends almost only on the math weight and Ukrainian loss on the Ukrainian weight: the two vectors barely interfere. TIES and Iso-C exist to resolve interference, and here there is little to resolve.
- **The price is paid by a third task.** English, which nobody trained on, gets 4.5% worse under task arithmetic and the loss grows with the total weight added. Plain averaging is the gentlest (1.0% worse) and its math loss is 26% higher than task arithmetic's.

## What this does not show

Two tasks on a 135M model are the easy case for merging: the papers behind TIES and Iso-C merge 8 to 20 task vectors, where interference is much stronger. Each specialist was trained once, so the intervals cover the choice of test sequences and not the seed of fine-tuning. DARE ran with one random mask at a fixed drop rate and the weights tuned for task arithmetic. The scores are losses, not accuracy on the final GSM8K number.

## References

- Ilharco et al., 2023. [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089).
- Yadav et al., 2023. [TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708).
- Yu et al., 2024. [Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://arxiv.org/abs/2311.03099) (DARE).
- Marczak et al., 2025. [No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces](https://arxiv.org/abs/2502.04959) (Iso-C).
- Cobbe et al., 2021. [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) (GSM8K).

## License

Apache-2.0, see [LICENSE](LICENSE). The model and the datasets keep their own licenses and are downloaded, not redistributed.
