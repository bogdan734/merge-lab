from mergelab.stats import paired_interval


def test_interval_excludes_zero_when_one_model_is_better_on_every_sequence():
    a = [(10.0 + i % 3, 10) for i in range(60)]
    b = [(total * 1.1, count) for total, count in a]
    low, high = paired_interval(a, b)
    assert 9.0 < low <= high < 11.0  # b is 10% worse everywhere


def test_interval_covers_zero_for_noise_around_the_same_mean():
    a = [(10.0 + (i % 5), 10) for i in range(60)]
    b = [(10.0 + ((i + 2) % 5), 10) for i in range(60)]
    low, high = paired_interval(a, b)
    assert low < 0.0 < high
