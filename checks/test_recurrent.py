"""Check the QVR recurrence and one Quivers optimizer update against PyTorch."""

import pytest
import torch
from torch.nn import functional as F

from qvr_lm.recurrent import RecurrentLM


def oracle(params, prefixes):
    """Evaluate each prefix separately, including every hidden-to-hidden update."""
    rows = []
    for prefix in prefixes:
        state = params["start"]
        for token in prefix:
            state = torch.tanh(
                params["embedding"][token]
                + state @ params["transition"]
                + params["bias"]
            )
        rows.append(state @ params["readout"] + params["offset"])
    return torch.stack(rows)


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        return RecurrentLM(5, 3)


@pytest.mark.parametrize("prefixes", [[[1]], [[1, 2], [2, 1]], [[2, 0, 2], [2, 0, 1]]])
def test_conditional_logits(model, prefixes):
    prefixes = torch.tensor(prefixes)
    params = model.state_dict()
    expected = oracle(params, prefixes)
    actual = model(prefixes)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.softmax(-1).sum(-1), torch.ones(len(prefixes)))


def test_quivers_update_matches_cross_entropy(model):
    prefixes = torch.tensor([[0, 2, 4], [1, 3, 0], [2, 1, 2], [4, 0, 1]])
    targets = torch.tensor([2, 4, 3, 0])
    oracle_params = {
        name: value.detach().clone().requires_grad_()
        for name, value in model.named_parameters()
    }
    optimizer = torch.optim.SGD(oracle_params.values(), lr=0.05)
    expected = F.cross_entropy(
        oracle({**oracle_params, "start": model.start}, prefixes),
        targets,
        reduction="sum",
    )
    expected.backward()
    optimizer.step()

    losses = model.fit_batch(
        prefixes, targets, torch.optim.SGD(model.parameters(), lr=0.05)
    )
    assert losses == pytest.approx((expected.item(),), rel=1e-5)
    for name, trained in model.named_parameters():
        torch.testing.assert_close(trained, oracle_params[name])
    with torch.no_grad():
        fitted_loss = F.cross_entropy(model(prefixes), targets, reduction="sum").item()
    assert fitted_loss < losses[0]


def test_checkpoint_preserves_predictions_at_new_length(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    model.fit_batch(torch.tensor([[0], [1]]), torch.tensor([1, 2]), optimizer, steps=2)
    restored = RecurrentLM(5, 3)
    restored.load_state_dict(model.state_dict())
    probes = torch.tensor([[0, 1, 2, 3], [2, 3, 0, 1]])
    torch.testing.assert_close(restored(probes), model(probes))


@pytest.mark.parametrize(
    ("prefixes", "message"),
    [
        (torch.tensor([1, 2]), "shape"),
        (torch.empty(1, 0, dtype=torch.long), "positive"),
        (torch.tensor([[-1]]), "vocabulary"),
        (torch.tensor([[5]]), "vocabulary"),
        (torch.tensor([[1.0]]), "torch.long"),
    ],
)
def test_invalid_prefix(model, prefixes, message):
    with pytest.raises(ValueError, match=message):
        model(prefixes)


@pytest.mark.parametrize(
    ("targets", "message"),
    [(torch.tensor([1]), "one token"), (torch.tensor([1, 5]), "vocabulary")],
)
def test_invalid_target(model, targets, message):
    with pytest.raises(ValueError, match=message):
        model.fit_batch(
            torch.tensor([[0], [1]]), targets, torch.optim.SGD(model.parameters())
        )


@pytest.mark.parametrize(("vocab", "hidden"), [(0, 2), (4, -1), (True, 3)])
def test_invalid_dimensions(vocab, hidden):
    with pytest.raises(ValueError, match="positive integer"):
        RecurrentLM(vocab, hidden)
