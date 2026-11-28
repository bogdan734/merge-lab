import random

Sums = list[tuple[float, int]]  # per sequence: summed loss, labelled positions


def paired_interval(a: Sums, b: Sums, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the loss change from a to b in percent, resampling the same sequences for both."""
    rng = random.Random(seed)
    n = len(a)
    changes = []
    for _ in range(draws):
        picks = [rng.randrange(n) for _ in range(n)]
        loss_a = sum(a[i][0] for i in picks) / sum(a[i][1] for i in picks)
        loss_b = sum(b[i][0] for i in picks) / sum(b[i][1] for i in picks)
        changes.append(100 * (loss_b - loss_a) / loss_a)
    changes.sort()
    return changes[int(0.025 * draws)], changes[int(0.975 * draws) - 1]
