import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from mergelab.experiments import GRID, RESULTS
from mergelab.stats import paired_interval

SURFACE, INK, MUTED = "#0D0A1A", "#F5EFE6", "#A39FCB"
TASKS = (("math", "GSM8K answers"), ("uk", "Ukrainian text"), ("en", "English text"))


def change_grid(result: dict, task: str) -> list[list[float]]:
    """Percent change of dev loss against the base for every (math weight, uk weight); negative is better."""
    base = result["dev_base"][task]
    return [[100 * (result["grid"][f"{lm},{lu}"][task] - base) / base for lu in GRID] for lm in GRID]


def figure(result: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("gain", ["#0891B2", "#2A2540", "#B08A30"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), dpi=200, facecolor=SURFACE)
    for ax, (task, title) in zip(axes, TASKS, strict=True):
        grid = change_grid(result, task)
        limit = max(abs(v) for row in grid for v in row) or 1.0
        ax.imshow(grid, cmap=cmap, norm=TwoSlopeNorm(0, -limit, limit), origin="lower")
        for i, row in enumerate(grid):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:+.0f}", ha="center", va="center", color=INK, fontsize=7)
        ax.set_xticks(range(len(GRID)), [str(g) for g in GRID])
        ax.set_yticks(range(len(GRID)), [str(g) for g in GRID])
        ax.set_xlabel("weight of the Ukrainian vector", color=MUTED, fontsize=8)
        ax.set_title(f"{title}: loss change, %", color=INK, fontsize=9)
        ax.tick_params(colors=MUTED, length=0, labelsize=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("weight of the math vector", color=MUTED, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def results_table(result: dict) -> str:
    """Markdown table of test losses and their change against the base model."""
    base = result["test"]["base"]
    lines = ["| Model | GSM8K answer loss | Ukrainian loss | English loss |", "|---|---|---|---|"]
    for name, losses in result["test"].items():
        cells = [
            f"{losses[t]:.3f}" + ("" if name == "base" else f" ({100 * (losses[t] - base[t]) / base[t]:+.1f}%)")
            for t, _ in TASKS
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def comparison_table(result: dict) -> str:
    """Markdown table: loss change of every merge against task arithmetic with a paired 95% interval, in percent."""
    reference = next(name for name in result["test_sums"] if name.startswith("task arithmetic"))
    lines = [f"| Against {reference} | GSM8K answers | Ukrainian text | English text |", "|---|---|---|---|"]
    for name, sums in result["test_sums"].items():
        if name in ("base", reference) or name.endswith("specialist"):
            continue
        cells = []
        for task, _ in TASKS:
            low, high = paired_interval(result["test_sums"][reference][task], sums[task])
            cells.append(f"{low:+.1f} to {high:+.1f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m mergelab.plot", description="Draw the grid and print the test table."
    ).parse_args(argv)
    result = json.loads(RESULTS.read_text())
    figure(result, Path("assets/grid.png"))
    print(results_table(result))
    print()
    print(comparison_table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
