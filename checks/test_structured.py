"""Check marginal likelihoods against explicit path and tree enumeration."""

from collections import Counter
from copy import deepcopy
from itertools import product
from math import comb

import pytest
import torch

from qvr_lm.distributions import fit_strings, fit_preferences, Preference
from qvr_lm.structured import HiddenMarkovModel, ProbabilisticGrammar, lexical_em_step


def make_model(cls, vocabulary=2, states=2):
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = cls(vocabulary, states).double()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_()
    return model


def compare_gradients(model, actual, expected):
    actual_grad = torch.autograd.grad(actual, tuple(model.parameters()))
    expected_grad = torch.autograd.grad(expected, tuple(model.parameters()))
    for a, e in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-11)


def test_forward_and_backward_against_all_hidden_paths():
    model = make_model(HiddenMarkovModel, 3)
    word = (2, 1, 0, 2)
    pi = model.initial_logits.softmax(0)
    move = model.transition_logits.softmax(1)
    emission = model.emission_logits.softmax(1)
    stop = model.min_stop + (1 - model.min_stop) * model.stop_logits.sigmoid()
    paths = {}
    for path in product(range(model.states), repeat=len(word)):
        previous = path[0]
        weight = (1 - stop[0]) * pi[previous] * emission[previous, word[0]]
        for token, next_state in zip(word[1:], path[1:], strict=True):
            weight = weight * (1 - stop[1 + previous]) * move[previous, next_state]
            weight = weight * emission[next_state, token]
            previous = next_state
        paths[path] = weight * stop[1 + previous]
    total = sum(paths.values())
    score = model.log_mass(word)
    torch.testing.assert_close(score, total.log())
    posterior = torch.stack(
        [
            torch.stack(
                [
                    sum(weight for path, weight in paths.items() if path[i] == state)
                    for state in range(model.states)
                ]
            )
            / total
            for i in range(len(word))
        ]
    )
    torch.testing.assert_close(model.state_posterior(word), posterior)
    counts = torch.zeros_like(model.emission_logits)
    for i, token in enumerate(word):
        counts[:, token] += posterior[i]
    torch.testing.assert_close(model.lexical_counts(word), counts)
    compare_gradients(model, score, total.log())


def test_inside_and_root_against_all_binary_derivations():
    model = make_model(ProbabilisticGrammar, 3)
    word = (2, 1, 0)
    categories = range(model.nonterminals)
    empty = model.empty_logit.sigmoid()
    root = model.root_logits.softmax(0)
    branch = model.max_branch * model.branch_logits.sigmoid()
    lexical = model.lexical_logits.softmax(1)
    pairs = model.binary_logits.flatten(1).softmax(1).reshape_as(model.binary_logits)

    def derivations(tokens):
        if len(tokens) == 1:
            for parent in categories:
                yield (
                    parent,
                    (1 - branch[parent]) * lexical[parent, tokens[0]],
                    (parent,),
                )
            return
        for split in range(1, len(tokens)):
            for left, left_weight, left_leaves in derivations(tokens[:split]):
                for right, right_weight, right_leaves in derivations(tokens[split:]):
                    for parent in categories:
                        rule = branch[parent] * pairs[parent, left, right]
                        yield (
                            parent,
                            rule * left_weight * right_weight,
                            left_leaves + right_leaves,
                        )

    trees = list(derivations(word))
    assert len(trees) == 64  # Two bracketings, each with five binary category choices.
    by_root = torch.stack(
        [
            (1 - empty)
            * root[parent]
            * sum(w for node, w, _ in trees if node == parent)
            for parent in categories
        ]
    )
    total = by_root.sum()
    score = model.log_mass(word)
    torch.testing.assert_close(score, total.log())
    torch.testing.assert_close(model.root_posterior(word), by_root / total)
    counts = torch.zeros_like(model.lexical_logits)
    for node, weight, leaves in trees:
        probability = (1 - empty) * root[node] * weight / total
        for parent, token in zip(leaves, word, strict=True):
            counts[parent, token] += probability
    torch.testing.assert_close(model.lexical_counts(word), counts)
    compare_gradients(model, score, total.log())


def finite_length_mass(model, length):
    words = product(range(model.vocabulary), repeat=length)
    return torch.stack([model.log_mass(word).exp() for word in words]).sum()


@torch.no_grad()
def test_hmm_length_distribution_including_remaining_tail():
    model = make_model(HiddenMarkovModel, states=1)
    s0, s1 = model.min_stop + (1 - model.min_stop) * model.stop_logits.sigmoid()
    torch.testing.assert_close(finite_length_mass(model, 0), s0)
    total = s0
    for n in range(1, 6):
        mass = finite_length_mass(model, n)
        torch.testing.assert_close(mass, (1 - s0) * (1 - s1) ** (n - 1) * s1)
        total = total + mass
    torch.testing.assert_close(total + (1 - s0) * (1 - s1) ** 5, torch.ones_like(total))


@torch.no_grad()
def test_recursive_grammar_length_distribution_counts_binary_tree_shapes():
    model = make_model(ProbabilisticGrammar, states=1)
    branch = model.max_branch * model.branch_logits[0].sigmoid()
    empty = model.empty_logit.sigmoid()
    torch.testing.assert_close(finite_length_mass(model, 0), empty)
    for n in range(1, 6):
        catalan = comb(2 * n - 2, n - 1) // n
        mass = (1 - empty) * catalan * branch ** (n - 1) * (1 - branch) ** n
        torch.testing.assert_close(finite_length_mass(model, n), mass)


@pytest.mark.parametrize("cls", [HiddenMarkovModel, ProbabilisticGrammar])
def test_samples_match_empty_lexical_and_two_token_events(cls):
    model = make_model(cls)
    generator = torch.Generator().manual_seed(164)
    global_state = torch.get_rng_state()
    draws = [model.sample(generator=generator) for _ in range(1800)]
    assert torch.equal(global_state, torch.get_rng_state())
    generator.manual_seed(164)
    assert draws[:30] == [model.sample(generator=generator) for _ in range(30)]
    assert all(0 <= token < model.vocabulary for word in draws for token in word)
    counts = Counter(draws)
    for event in ((), (0,), (1,), (0, 1), (1, 0)):
        probability = model.log_mass(event).exp().item()
        se = (probability * (1 - probability) / len(draws)) ** 0.5
        assert abs(counts[event] / len(draws) - probability) < 5 * se + 1 / len(draws)


@pytest.mark.parametrize("cls", [HiddenMarkovModel, ProbabilisticGrammar])
def test_unannotated_string_likelihood_improves_after_training(cls):
    model = make_model(cls)
    data = [(), (0,), (0, 1), (0, 1), (1, 0, 1, 0)]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    losses = []
    for _ in range(8):
        optimizer.zero_grad()
        loss = -torch.stack([model.log_mass(word) for word in data]).mean()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("cls", [HiddenMarkovModel, ProbabilisticGrammar])
def test_improbable_emissions_still_have_finite_log_mass(cls):
    model = make_model(cls)
    with torch.no_grad():
        emissions = (
            model.emission_logits if cls is HiddenMarkovModel else model.lexical_logits
        )
        emissions[:, 0].fill_(-1000)
        if cls is HiddenMarkovModel:
            model.stop_logits.fill_(1000)
        else:
            model.branch_logits.fill_(-1000)
    score = model.log_mass((0, 0, 0))
    assert torch.isfinite(score) and score < -2500
    score.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("cls", [HiddenMarkovModel, ProbabilisticGrammar])
def test_vocabulary_support_and_argument_types(cls):
    model = make_model(cls)
    for invalid in ((-1,), (model.vocabulary,)):
        assert torch.isneginf(model.log_mass(invalid))
    for invalid in ([0], (True,), (0.5,)):
        with pytest.raises(TypeError):
            model.log_mass(invalid)
    for dimensions in ((0, 1), (1, -1), (1, True), (2.5, 2)):
        with pytest.raises(ValueError):
            cls(*dimensions)


def test_posteriors_at_zero_support_or_empty_yield():
    chain = make_model(HiddenMarkovModel)
    grammar = make_model(ProbabilisticGrammar)
    assert chain.state_posterior(()).shape == (0, chain.states)
    with pytest.raises(ValueError):
        chain.state_posterior((2,))
    for word in ((), (2,)):
        with pytest.raises(ValueError):
            grammar.root_posterior(word)


@pytest.mark.parametrize("bound", [0, -0.1, 0.5, 1, float("nan")])
def test_grammar_rejects_branching_without_subcritical_bound(bound):
    with pytest.raises(ValueError):
        ProbabilisticGrammar(2, 2, max_branch=bound)


@pytest.mark.parametrize("bound", [0, -0.1, 1, 2, float("nan")])
def test_chain_rejects_invalid_stopping_floor(bound):
    with pytest.raises(ValueError):
        HiddenMarkovModel(2, 2, min_stop=bound)


@pytest.mark.parametrize("cls", [HiddenMarkovModel, ProbabilisticGrammar])
def test_package_trainers_use_marginal_scores_for_strings_and_preferences(cls):
    model = make_model(cls)
    history = fit_strings(model, [[(), (0, 1)]] * 4, learning_rate=0.02)
    assert len(history) == 4 and history[-1] < history[0]

    reference = deepcopy(model)
    chosen, rejected = (0, 1), (1, 0)
    initial_odds = (reference.log_mass(chosen) - reference.log_mass(rejected)).item()
    judgments = [Preference(chosen=chosen, rejected=rejected)]
    history = fit_preferences(model, reference, [judgments] * 4, learning_rate=0.02)
    assert len(history) == 4 and history[-1] < history[0]
    assert (model.log_mass(chosen) - model.log_mass(rejected)).item() > initial_odds
    assert (
        reference.log_mass(chosen) - reference.log_mass(rejected)
    ).item() == initial_odds


@pytest.mark.parametrize("cls", [HiddenMarkovModel, ProbabilisticGrammar])
def test_lexical_em_increases_likelihood_and_preserves_unobserved_support(cls):
    model = make_model(cls, vocabulary=3)
    fixed = [
        (p, p.detach().clone())
        for p in model.parameters()
        if p is not model.lexical_logits
    ]
    words = [(), (0,), (0, 1), (1, 0, 0)]
    before = sum(model.log_mass(w).item() for w in words)
    rows = model.lexical_logits.softmax(1).detach().clone()
    counts = lexical_em_step(model, iter(words), rate=0.75)
    torch.testing.assert_close(counts.sum(0), counts.new_tensor([4.0, 2.0, 0.0]))
    target = counts / counts.sum(1, keepdim=True)
    torch.testing.assert_close(
        model.lexical_logits.softmax(1), 0.25 * rows + 0.75 * target
    )
    assert sum(model.log_mass(w).item() for w in words) > before
    assert torch.isfinite(model.log_mass((2,)))
    assert all(torch.equal(current, old) for current, old in fixed)
    assert all(p.grad is None for p in model.parameters())
    first = model.lexical_logits.detach().clone()
    assert lexical_em_step(model, [(), ()]).sum() == 0
    torch.testing.assert_close(model.lexical_logits, first)
    with pytest.raises(ValueError):
        lexical_em_step(model, [(3,)])
    for rate in (0, 1, float("nan")):
        with pytest.raises(ValueError):
            lexical_em_step(model, words, rate=rate)
