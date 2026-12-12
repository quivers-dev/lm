from copy import deepcopy
from math import log

import pytest
import torch
from torch import nn

from qvr_lm.autoregressive import AutoregressiveLM, SamplingLimit
from qvr_lm.distributions import (
    FiniteLanguageModel,
    Mixture,
    Preference,
    conditional_log_probs,
    corpus_loss,
    distill_strings,
    estimate_event,
    event_log_mass,
    fit_preferences,
    fit_rankings,
    fit_rewards,
    fit_strings,
)
from qvr_lm.latent import (
    NoiseContrastiveModel,
    fit_latent,
    importance_estimate,
    marginal_log_mass,
)


def lexicon(*words):
    return FiniteLanguageModel(words).double()


def test_score_event_and_condition_on_overlapping_encodings():
    lm = lexicon((1,), (2, 3), (4,))
    assert event_log_mass(lm, [(1,), (2, 3)]).exp().item() == pytest.approx(2 / 3)
    assert conditional_log_probs(
        lm, [(2, 3), (5,), (1,)]
    ).exp().tolist() == pytest.approx([0.5, 0, 0.5])
    assert event_log_mass(lm, []).isneginf()
    assert event_log_mass(lm, [(5,)]).isneginf()
    assert corpus_loss(lm, [(5,)]).isposinf()
    with pytest.raises(ValueError, match="distinct"):
        event_log_mass(lm, [(1,), (1,)])
    with pytest.raises(ValueError, match="zero probability"):
        conditional_log_probs(lm, [(5,)])
    with pytest.raises(ValueError, match="zero probability"):
        fit_strings(lm, [[(5,)]])
    with pytest.raises(ValueError, match="at least one"):
        corpus_loss(lm, [])


def test_finite_energy_normalization_and_mixture_gradients():
    class Energy(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(log(2.0), dtype=torch.float64))

        def forward(self, word):
            return self.weight * len(word)

    energy = Energy()
    weighted = FiniteLanguageModel(["", "a"], energy)
    combined = Mixture([weighted, lexicon("a", "b")]).double()
    assert [combined.log_mass(w).exp().item() for w in ("", "a", "b")] == pytest.approx(
        [1 / 6, 7 / 12, 1 / 4]
    )
    assert combined.log_mass("x").isneginf()
    combined.log_mass("a").backward()
    assert energy.weight.grad > 0 and combined.logits.grad[0] > 0
    hits, total = estimate_event(
        combined,
        lambda w: w == "a",
        samples=1000,
        generator=torch.Generator().manual_seed(2),
    )
    assert hits / total == pytest.approx(7 / 12, abs=0.06)


def test_user_defined_model_and_string_level_post_training():
    class Coin(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(0.0))

        def log_mass(self, word):
            logit = self.bias if word == "yes" else -self.bias
            return torch.nn.functional.logsigmoid(logit)

        def sample(self, *, generator):
            return (
                "yes"
                if torch.rand((), generator=generator) < self.bias.sigmoid()
                else "no"
            )

    model = Coin()
    fit_strings(model, [["yes", "yes", "no"]], learning_rate=0.1)
    first = model.bias.item()
    reference = deepcopy(model)
    history = fit_preferences(
        model, reference, [[Preference("yes", "no")]], learning_rate=0.1
    )
    assert history[0] == pytest.approx(log(2))
    assert model.bias > first and reference.bias == first
    second = model.bias.item()
    fit_rewards(
        model,
        lambda word: float(word == "yes"),
        steps=2,
        samples_per_step=12,
        generator=torch.Generator().manual_seed(53),
        learning_rate=0.1,
    )
    assert model.bias > second
    assert reference.bias.grad is None
    with pytest.raises(ValueError, match="independent"):
        fit_preferences(model, model, [])
    with pytest.raises(ValueError, match="finite"):
        fit_rewards(model, lambda w: float("nan"), steps=1, samples_per_step=2)


def test_listwise_choice_reduces_to_pairwise_choice_and_rejects_ties():
    lm = lexicon("a", "b", "c")
    ref = deepcopy(lm)
    optimizer = torch.optim.SGD(lm.parameters(), lr=0.1)
    loss = fit_rankings(lm, ref, [[["c", "b", "a"]]], beta=1, optimizer=optimizer)
    assert loss[0] == pytest.approx(log(6))
    assert lm.logits.tolist() == sorted(lm.logits.tolist())
    expected = fit_preferences(deepcopy(lm), ref, [[Preference("a", "c")]], beta=0.3)
    assert fit_rankings(lm, ref, [[["a", "c"]]], beta=0.3) == pytest.approx(expected)
    with pytest.raises(ValueError, match="distinct"):
        fit_rankings(lm, ref, [[["a", "a"]]])


def test_distill_from_teacher_with_only_a_sampler():
    class Teacher:
        def sample(self, *, generator):
            return "rare"

    lm = lexicon("rare", "other")
    losses = distill_strings(
        lm, Teacher(), steps=3, samples_per_step=2, learning_rate=0.1
    )
    assert losses[-1] < losses[0]


def test_importance_correction_exact_marginal_and_effective_size():
    def joint(_, z):
        return torch.tensor(log([0.3, 0.1][z]), dtype=torch.float64)

    estimate = importance_estimate(
        joint,
        "",
        [
            (0, torch.tensor(log(0.5), dtype=torch.float64)),
            (1, torch.tensor(log(0.5), dtype=torch.float64)),
        ],
    )
    assert estimate.log_mean_weight.item() == pytest.approx(log(0.4))
    assert estimate.normalized_weights.tolist() == pytest.approx([0.75, 0.25])
    assert estimate.effective_sample_size.item() == pytest.approx(1.6)
    assert marginal_log_mass(joint, "", [0, 1]).item() == pytest.approx(log(0.4))
    with pytest.raises(ValueError, match="all importance"):
        importance_estimate(
            lambda w, z: torch.tensor(-torch.inf), "", [(0, torch.tensor(0.0))]
        )
    with pytest.raises(ValueError, match="distinct"):
        marginal_log_mass(joint, "", [0, 0])


def test_fixed_proposal_latent_training_retains_model_gradient():
    class Joint(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(2, 2))

        def log_joint(self, word, z):
            return self.logits.flatten().log_softmax(0).reshape(2, 2)[word, z]

    model = Joint()

    def proposal(_, generator):
        z = torch.randint(2, (), generator=generator).item()
        return z, torch.tensor(log(0.5))

    fit_latent(
        model,
        [[1]] * 3,
        proposal,
        draws=8,
        generator=torch.Generator().manual_seed(3),
        learning_rate=0.1,
    )
    assert marginal_log_mass(model.log_joint, 1, [0, 1]).exp() > 0.5


def test_noise_contrastive_estimation_with_fixed_noise():
    class Weight(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor(0.0))

        def forward(self, word):
            return self.w * (word == "a")

    model = NoiseContrastiveModel(Weight())
    noise = lexicon("a", "b")
    value = model.loss(["a"], ["b", "b"], noise)
    assert value.item() == pytest.approx(log(2))
    value.backward()
    assert model.log_weight.w.grad < 0 and model.log_partition.grad < 0
    assert noise.logits.grad is None
    with torch.no_grad():
        model.log_partition.fill_(log(2))
    model.fit(
        [["a"] * 32] * 2,
        noise,
        noise_per_word=4,
        generator=torch.Generator().manual_seed(8),
    )
    assert model.log_weight.w > 0
    with pytest.raises(ValueError, match="noise law"):
        model.loss(["c"], ["a"], noise)


def test_prefix_mass_multiple_stop_ids_and_sampling_budget():
    def next_logits(prefix):
        return torch.tensor([0.5, 0.125, 0.375]).log()

    lm = AutoregressiveLM(next_logits, stops=[1, 2], vocabulary=3)
    assert lm.prefix_log_mass((0, 0)).exp() == pytest.approx(0.25)
    assert lm.log_mass((0, 0)).exp() == pytest.approx(0.125)
    assert lm.log_mass(()).exp() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="ordinary"):
        lm.log_mass((2,))

    def stop_after_one(prefix):
        return (
            torch.tensor([-torch.inf, 0.0])
            if prefix
            else torch.tensor([0.0, -torch.inf])
        )

    one = AutoregressiveLM(stop_after_one, stops=[1], vocabulary=2)
    assert one.sample(max_new_tokens=1) == (0,)
    assert one.complete((0,), max_new_tokens=0) == ()
    with pytest.raises(SamplingLimit):
        one.sample(max_new_tokens=0)
    with pytest.raises(ValueError, match="zero probability"):
        one.complete((0, 0))
    assert one.log_mass(()).isneginf()


@pytest.mark.parametrize("task", ["causal", "seq2seq"])
def test_checkpoint_distribution_with_eos_matches_teacher_forcing(make_lm, task):
    checkpoint = make_lm(task)
    conditioned = checkpoint.as_distribution("child").eval()
    target = (7, 6)
    score = conditioned.log_mass(target)
    step = conditioned.next_logits
    logits = torch.stack([step(target[:i]).log_softmax(0) for i in range(3)])
    assert score.item() == pytest.approx(
        (logits[0, 7] + logits[1, 6] + logits[2, 3]).item(), abs=2e-6
    )
    if task == "causal":
        assert checkpoint.as_distribution().log_mass(target).item() == pytest.approx(
            checkpoint.terminated_log_probability(target)
        )
    score.backward()
    assert any(p.grad is not None for p in checkpoint.model.parameters())
    with pytest.raises(ValueError, match="masked"):
        make_lm("masked").as_distribution()


def test_forced_horizon_and_sampling_budget_have_different_laws():
    lm = AutoregressiveLM(
        lambda prefix: torch.zeros(2), vocabulary=2, stops=[1], max_length=2
    )
    assert [lm.log_mass((0,) * n).exp().item() for n in range(4)] == pytest.approx(
        [0.5, 0.25, 0.25, 0]
    )
    assert lm.complete((0, 0), max_new_tokens=0) == ()
    assert lm.prefix_log_mass((0, 0, 0)).isneginf()


def test_short_checkpoint_window_defines_termination(make_lm):
    checkpoint = make_lm("causal")
    lm = checkpoint.as_distribution("child")
    assert lm.max_length == 38
    with pytest.raises(ValueError, match="context window"):
        checkpoint.as_distribution("child", max_length=40)
    limited = checkpoint.as_distribution(max_length=0)
    assert limited.log_mass(()).item() == 0
    assert limited.sample() == ()


def test_conditional_training_keeps_the_source_with_both_members_of_a_pair():
    from qvr_lm.distributions import (
        ConditionalExample,
        ConditionalPreference,
        fit_conditionals,
        fit_conditional_preferences,
    )

    # Using a ModuleDict gives two source-specific distributions one optimizer.
    policy = nn.ModuleDict({source: lexicon("a", "b") for source in ("left", "right")})

    def given(module, source):
        return module[source]

    observations = [ConditionalExample("left", "a"), ConditionalExample("right", "b")]
    fit_conditionals(policy, [observations], given, learning_rate=0.1)
    ref = deepcopy(policy)
    rankings = [
        ConditionalPreference("left", "a", "b"),
        ConditionalPreference("right", "b", "a"),
    ]
    loss = fit_conditional_preferences(
        policy, ref, [rankings], given, learning_rate=0.05
    )
    assert loss[0] == pytest.approx(log(2))
    assert policy["left"].logits[0] > ref["left"].logits[0] > 0
    assert policy["right"].logits[1] > ref["right"].logits[1] > 0
