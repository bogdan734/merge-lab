import pytest
import torch

from mergelab.merge import apply, dare, task_vector, ties

BASE = {"w": torch.zeros(4)}


def test_task_vector_is_the_difference_from_the_base():
    tuned = {"w": torch.tensor([1.0, -2.0, 0.0, 3.0])}
    assert torch.equal(task_vector(tuned, BASE)["w"], tuned["w"])


def test_apply_adds_weighted_vectors_to_the_base():
    a = {"w": torch.tensor([1.0, 0.0, 0.0, 0.0])}
    b = {"w": torch.tensor([0.0, 2.0, 0.0, 0.0])}
    merged = apply(BASE, [a, b], [0.5, 0.25])
    assert merged["w"].tolist() == [0.5, 0.5, 0.0, 0.0]


def test_apply_leaves_the_base_untouched():
    base = {"w": torch.ones(4)}
    apply(base, [{"w": torch.ones(4)}], [1.0])
    assert base["w"].tolist() == [1.0] * 4


def test_ties_trims_small_entries():
    vector = {"w": torch.tensor([0.1, -5.0, 0.2, 4.0])}
    merged = ties([vector], density=0.5)
    assert merged["w"].tolist() == [0.0, -5.0, 0.0, 4.0]


def test_ties_keeps_only_entries_that_agree_with_the_elected_sign():
    a = {"w": torch.tensor([3.0, 1.0, 0.0, 0.0])}
    b = {"w": torch.tensor([-1.0, 1.0, 0.0, 0.0])}
    merged = ties([a, b], density=1.0)
    # first entry: sum is +2, so the sign is +, and only a's +3 is averaged
    assert merged["w"].tolist() == pytest.approx([3.0, 1.0, 0.0, 0.0])


def test_dare_keeps_the_expected_value():
    vector = {"w": torch.ones(100_000)}
    dropped = dare(vector, drop=0.9, generator=torch.Generator().manual_seed(0))
    kept = dropped["w"] != 0
    assert 0.08 < kept.float().mean().item() < 0.12
    assert dropped["w"][kept].unique().tolist() == pytest.approx([10.0])
    assert dropped["w"].mean().item() == pytest.approx(1.0, abs=0.05)


def test_iso_c_flattens_the_spectrum_and_keeps_the_directions():
    from mergelab.merge import iso_c

    u, _ = torch.linalg.qr(torch.randn(6, 2))
    v, _ = torch.linalg.qr(torch.randn(5, 2))
    a = {"m": u @ torch.diag(torch.tensor([3.0, 0.0])) @ v.T, "b": torch.ones(3)}
    b = {"m": u @ torch.diag(torch.tensor([0.0, 1.0])) @ v.T, "b": torch.ones(3)}
    merged = iso_c([a, b])
    s = torch.linalg.svdvals(merged["m"])
    assert s[:2].tolist() == pytest.approx([2.0, 2.0], abs=1e-5)  # mean of 3 and 1, for both directions
    assert torch.allclose(u.T @ merged["m"] @ v, torch.eye(2) * 2.0, atol=1e-5)
    assert merged["b"].tolist() == [2.0, 2.0, 2.0]  # vectors and norms are summed, as in task arithmetic
