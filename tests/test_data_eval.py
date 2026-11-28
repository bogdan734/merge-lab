import torch

from mergelab.data import pad, windows
from mergelab.train_eval import mean_loss


class _Uniform(torch.nn.Module):
    """A model whose logits are all zero, so its loss is log(vocab) at every position."""

    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask=None):
        logits = torch.zeros(*input_ids.shape, self.vocab, device=input_ids.device) + 0 * self.dummy
        return type("Out", (), {"logits": logits})()


def test_pad_masks_padding_out_of_the_loss():
    ids, mask, labels = pad(
        [(torch.tensor([1, 2, 3]), torch.tensor([-100, 2, 3])), (torch.tensor([4]), torch.tensor([4]))], 0
    )
    assert ids.tolist() == [[1, 2, 3], [4, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    assert labels.tolist() == [[-100, 2, 3], [4, -100, -100]]


def test_windows_are_contiguous_slices():
    ids = torch.arange(100)
    w = windows(ids, ctx=5, count=3, generator=torch.Generator().manual_seed(0))
    assert w.shape == (3, 5)
    assert all((row[1:] - row[:-1] == 1).all() for row in w)


def test_mean_loss_of_a_uniform_model_is_log_vocab():
    batch = pad([(torch.tensor([1, 2, 3, 4]), torch.tensor([-100, -100, 3, 4]))], 0)
    assert abs(mean_loss(_Uniform(16), [batch]) - torch.log(torch.tensor(16.0)).item()) < 1e-5
