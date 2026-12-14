from math import inf, log, nan, sqrt

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch import nn
from transformers import GPT2Config, PreTrainedTokenizerFast

from qvr_lm import Checkpoint, surprisal_profile, text_surprisals
from qvr_lm.autoregressive import AutoregressiveLM
from qvr_lm.corpus import train_byte_bpe
from qvr_lm.surprisal import _word_lengths, renyi_entropy, whitespace_initial

A, B, STOP = 0, 1, 2
ROWS = {
    (): (0.5, 0.0, 0.5),
    (A,): (0.0, 0.75, 0.25),
    (A, B): (0.0, 0.0, 1.0),
}


def table(prefix):
    row = ROWS.get(tuple(prefix), (1 / 3, 1 / 3, 1 / 3))
    return torch.tensor(row, dtype=torch.float64).log()


def toy(**options):
    return AutoregressiveLM(table, stops=[STOP], vocabulary=3, **options)


def marks(profile):
    assert profile.boundary is not None
    return profile.boundary


def binary(p):
    return -(p * log(p) + (1 - p) * log(1 - p))


def test_profile_lists_each_token_and_the_stop_and_sums_to_the_string_surprisal():
    model = toy()
    profile = surprisal_profile(model, (A, B))
    assert profile.tokens == (A, B)
    assert profile.surprisal.tolist() == pytest.approx([log(2), log(4 / 3), 0.0])
    assert profile.bits()[0].item() == pytest.approx(1.0)
    assert profile.total().item() == pytest.approx(-model.log_mass((A, B)).item())
    assert profile.entropy.tolist() == pytest.approx([log(2), binary(0.25), 0.0])
    assert profile.boundary is None and profile.word_initial is None

    empty = surprisal_profile(model, ())
    assert empty.surprisal.tolist() == pytest.approx([log(2)])
    assert empty.total().item() == pytest.approx(-model.log_mass(()).item())

    impossible = surprisal_profile(model, (B,))
    assert impossible.surprisal[0].isposinf()
    assert model.log_mass((B,)).isneginf()
    # The distribution after an impossible prefix is still the model's own.
    assert impossible.entropy[1].item() == pytest.approx(log(3))


def test_renyi_orders_decrease_and_reject_what_is_not_a_distribution():
    model = toy()
    after_a = {
        order: surprisal_profile(model, (A,), order=order).entropy[1].item()
        for order in (0.5, 1.0, 2.0)
    }
    assert after_a[0.5] == pytest.approx(2 * log(sqrt(0.75) + sqrt(0.25)))
    assert after_a[1.0] == pytest.approx(binary(0.25))
    assert after_a[2.0] == pytest.approx(-log(0.75**2 + 0.25**2))
    assert after_a[0.5] > after_a[1.0] > after_a[2.0]

    uniform = torch.full((2, 5), -log(5), dtype=torch.float64)
    for order in (0.25, 1, 3.0):
        assert renyi_entropy(uniform, order).tolist() == pytest.approx([log(5)] * 2)
    skewed = torch.tensor([0.7, 0.2, 0.1, 0.0], dtype=torch.float64).log()
    near = renyi_entropy(skewed, 1 + 1e-7).item()
    assert near == pytest.approx(renyi_entropy(skewed, 1.0).item(), abs=1e-6)

    for order in (0, -1.0, inf, nan, True, "1"):
        with pytest.raises(ValueError, match="finite positive"):
            renyi_entropy(uniform, order)
    with pytest.raises(ValueError, match="normalized"):
        renyi_entropy(uniform + 0.01)
    with pytest.raises(ValueError, match="normalized"):
        renyi_entropy(torch.full((3,), nan))
    with pytest.raises(TypeError, match="floating"):
        renyi_entropy(torch.zeros(3, dtype=torch.long))
    with pytest.raises(TypeError, match="floating"):
        renyi_entropy(torch.tensor(0.0))


def test_entropy_keeps_a_gradient_through_outcomes_of_probability_zero():
    logits = torch.tensor([0.0, -inf, 1.0], dtype=torch.float64, requires_grad=True)
    renyi_entropy(logits.log_softmax(0)).backward()
    grad = logits.grad
    assert grad is not None
    assert grad.isfinite().all()
    assert grad[1].item() == 0.0


def test_word_surprisals_partition_the_tokens_and_keep_the_stop_apart():
    profile = surprisal_profile(toy(), (A, B))
    assert profile.words([2]).tolist() == pytest.approx([log(8 / 3), 0.0])
    assert profile.words([1, 1]).tolist() == pytest.approx(profile.surprisal.tolist())
    for lengths in ([1], [3], [2, 0], [1, 1, 1], [-1, 3], [2.0], [True, 1]):
        with pytest.raises(ValueError, match="cover every token once"):
            profile.words(lengths)
    with pytest.raises(ValueError, match="without word-initial"):
        profile.words([2], boundaries=True)


def test_boundary_correction_charges_a_word_for_not_being_continued():
    model = toy()
    one = surprisal_profile(model, (A,), word_initial=[A])
    assert marks(one).tolist() == pytest.approx([0.0, log(4)])
    assert one.words([1]).tolist() == pytest.approx([log(2), log(4)])
    assert one.words([1], boundaries=True).tolist() == pytest.approx([log(8), 0.0])

    two = surprisal_profile(model, (A, B), word_initial=[A])
    corrected = two.words([2], boundaries=True)
    assert corrected.tolist() == pytest.approx([log(8 / 3), 0.0])
    # The corrections telescope to the boundary surprisal before the first token.
    assert corrected.sum().item() == pytest.approx((two.total() - marks(two)[0]).item())
    with pytest.raises(ValueError, match="only word-initial token"):
        two.words([1, 1], boundaries=True)
    with pytest.raises(ValueError, match="only word-initial token"):
        surprisal_profile(model, (A, B), word_initial=[A, B]).words(
            [2], boundaries=True
        )
    with pytest.raises(ValueError, match="cannot begin a word"):
        surprisal_profile(model, (A,), word_initial=[STOP])
    with pytest.raises(ValueError, match="in the vocabulary"):
        surprisal_profile(model, (A,), word_initial=[7])


def test_zero_boundary_mass_at_a_word_edge_is_rejected():
    rows = {(): (0.5, 0.5, 0.0), (A,): (0.0, 1.0, 0.0)}

    def never_stops_early(prefix):
        row = rows.get(tuple(prefix), (0.0, 0.0, 1.0))
        return torch.tensor(row, dtype=torch.float64).log()

    model = AutoregressiveLM(never_stops_early, stops=[STOP], vocabulary=3)
    profile = surprisal_profile(model, (A, B), word_initial=[A])
    assert marks(profile)[1].isposinf()
    # Half of the first draws begin with a symbol that cannot start a word, so
    # the word-level distribution conditions on the other half.
    assert profile.words([2], boundaries=True).tolist() == pytest.approx([0.0, 0.0])
    with pytest.raises(ValueError, match="zero boundary mass"):
        surprisal_profile(model, (A, A), word_initial=[A]).words(
            [1, 1], boundaries=True
        )


def test_several_stop_ids_form_one_outcome_and_a_horizon_forces_the_stop():
    def split_stop(_prefix):
        return torch.tensor([0.5, 0.25, 0.25], dtype=torch.float64).log()

    model = AutoregressiveLM(split_stop, stops=[1, 2], vocabulary=3)
    profile = surprisal_profile(model, (0,))
    assert profile.surprisal.tolist() == pytest.approx([log(2), log(2)])
    assert profile.entropy.tolist() == pytest.approx([log(2), log(2)])
    assert profile.total().item() == pytest.approx(-model.log_mass((0,)).item())

    bounded = AutoregressiveLM(split_stop, stops=[1, 2], vocabulary=3, max_length=2)
    forced = surprisal_profile(bounded, (0, 0), word_initial=[0])
    assert forced.surprisal.tolist() == pytest.approx([log(2), log(2), 0.0])
    assert forced.entropy.tolist() == pytest.approx([log(2), log(2), 0.0])
    assert marks(forced).tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert forced.total().item() == pytest.approx(-bounded.log_mass((0, 0)).item())
    with pytest.raises(ValueError, match="maximum length"):
        surprisal_profile(bounded, (0, 0, 0))
    with pytest.raises(ValueError, match="only ordinary tokens"):
        surprisal_profile(bounded, (0, 1))


def test_profile_gradients_match_the_string_log_probability():
    class Bigram(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(3)
            self.rows = nn.Parameter(torch.randn(4, 4, dtype=torch.float64))

        def forward(self, prefix):
            return self.rows[prefix[-1] if prefix else 3]

    with torch.random.fork_rng():
        net = Bigram()
    model = AutoregressiveLM(net, stops=[3], vocabulary=4)
    word = (0, 2, 1)
    (from_profile,) = torch.autograd.grad(
        surprisal_profile(model, word).total(), net.rows
    )
    (from_mass,) = torch.autograd.grad(-model.log_mass(word), net.rows)
    assert torch.allclose(from_profile, from_mass)
    (entropy_grad,) = torch.autograd.grad(
        surprisal_profile(model, word, order=2.0).entropy.sum(), net.rows
    )
    assert entropy_grad.isfinite().all() and entropy_grad.abs().sum() > 0


@pytest.fixture
def subword_lm():
    vocab = [
        "[PAD]",
        "[UNK]",
        "[BOS]",
        "[EOS]",
        "the",
        "child",
        "sle",
        "##pt",
        "##eps",
        "cab",
        "##inet",
        "##s",
    ]
    backend = Tokenizer(
        WordPiece(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
    )
    config = GPT2Config(
        vocab_size=len(vocab),
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
        n_embd=12,
        n_layer=1,
        n_head=2,
        n_positions=12,
        attn_pdrop=0,
        embd_pdrop=0,
        resid_pdrop=0,
    )
    with torch.random.fork_rng():
        torch.manual_seed(11)
        lm = Checkpoint.from_config(config, tokenizer, "causal")
    starts = [i for i, piece in enumerate(vocab) if i > 3 and piece[:2] != "##"]
    return lm, starts


def test_text_surprisals_sum_subword_tokens_within_each_word(subword_lm):
    lm, starts = subword_lm
    text = "the cabinets  slept"
    ids = lm.tokenizer.encode(text, add_special_tokens=False)
    assert ids == [4, 9, 10, 11, 6, 7]
    reading = text_surprisals(lm, text)
    assert reading.words == ("the", "cabinets", "slept")
    assert reading.lengths == (1, 3, 2)
    token = reading.profile.surprisal
    assert reading.surprisal.tolist() == pytest.approx(
        [token[0].item(), token[1:4].sum().item(), token[4:6].sum().item()]
    )
    assert reading.bits().tolist() == pytest.approx(
        (reading.surprisal / log(2)).tolist()
    )
    total = reading.surprisal.sum() + reading.stop
    assert total.item() == pytest.approx(-lm.terminated_log_probability(ids), rel=1e-5)
    assert not reading.surprisal.requires_grad

    # Every position is scored against the model's own next-token distribution.
    with torch.no_grad():
        logits = lm.model(input_ids=torch.tensor([[2, *ids]])).logits[0]
    steps = logits.float().log_softmax(-1)
    assert token[:-1].tolist() == pytest.approx(
        (-steps[range(len(ids)), ids]).tolist(), rel=1e-5
    )
    assert reading.profile.entropy.tolist() == pytest.approx(
        (-(steps.exp() * steps).sum(-1)).tolist(), rel=1e-5
    )

    corrected = text_surprisals(lm, text, word_initial=starts)
    boundary = -steps[:, [*starts, 3]].logsumexp(-1)
    edges = [0, 1, 4, 6]
    expected = [
        token[a:b].sum() + boundary[b] - boundary[a] for a, b in zip(edges, edges[1:])
    ]
    assert corrected.surprisal.tolist() == pytest.approx(
        [value.item() for value in expected], rel=1e-5
    )
    assert corrected.stop.item() == pytest.approx(
        (token[-1] - boundary[-1]).item(), rel=1e-5
    )
    assert (corrected.surprisal.sum() + corrected.stop).item() == pytest.approx(
        (total - boundary[0]).item(), rel=1e-5
    )
    # A continuation of the word has positive probability, so being exactly
    # this word is less probable than beginning with it.
    assert corrected.surprisal[2] + boundary[4] > reading.surprisal[2]


def test_text_surprisals_condition_on_a_prompt_and_reject_misaligned_input(
    subword_lm, make_lm
):
    lm, _ = subword_lm
    alone = text_surprisals(lm, "slept")
    prompted = text_surprisals(lm, "slept", context="the child")
    conditional = lm.as_distribution("the child")
    with torch.no_grad():
        expected = -conditional.prefix_log_mass(prompted.profile.tokens)
    assert prompted.surprisal.sum().item() == pytest.approx(expected.item(), rel=1e-5)
    assert prompted.surprisal.item() != pytest.approx(alone.surprisal.item())

    for blank in ("", "   "):
        with pytest.raises(ValueError, match="at least one word"):
            text_surprisals(lm, blank)
    with pytest.raises(ValueError, match="maximum length"):
        text_surprisals(lm, " ".join(["the"] * 12))
    with pytest.raises(ValueError, match="only word-initial token"):
        text_surprisals(lm, "the child", word_initial=[4])
    with pytest.raises(ValueError, match="masked conditional predictor"):
        text_surprisals(make_lm("masked"), "the child")

    target = text_surprisals(make_lm("seq2seq"), "fell asleep", context="the child")
    assert target.words == ("fell", "asleep") and target.lengths == (1, 1)
    assert target.surprisal.isfinite().all() and target.stop.isfinite()


def test_tokens_are_assigned_to_the_word_that_contains_their_characters():
    text = " ab  cd"
    assert _word_lengths(text, [(0, 2), (2, 3), (3, 5), (5, 7)]) == (2, 2)
    assert _word_lengths(text, [(1, 3), (3, 4), (4, 4), (5, 6), (6, 7)]) == (1, 4)
    with pytest.raises(ValueError, match="more than one word"):
        _word_lengths(text, [(1, 6), (6, 7)])
    with pytest.raises(ValueError, match="follows the last word"):
        _word_lengths("ab ", [(0, 2), (2, 3)])
    with pytest.raises(ValueError, match="received no token"):
        _word_lengths(text, [(5, 7)])


def test_whitespace_initial_tokens_mark_word_starts_in_a_byte_level_vocabulary():
    texts = ["apples are green"] * 4 + ["wood is brown"] * 4
    tokenizer = train_byte_bpe(iter(texts), vocab_size=290)
    starts = whitespace_initial(tokenizer)
    assert starts and not starts.intersection(tokenizer.all_special_ids)
    spaced = tokenizer.encode(" are", add_special_tokens=False)
    bare = tokenizer.encode("are", add_special_tokens=False)
    assert spaced[0] in starts and bare[0] not in starts
    assert all(tokenizer.decode([i])[0].isspace() for i in starts)

    config = GPT2Config(
        vocab_size=len(tokenizer),
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        n_embd=12,
        n_layer=1,
        n_head=2,
        n_positions=32,
        attn_pdrop=0,
        embd_pdrop=0,
        resid_pdrop=0,
    )
    with torch.random.fork_rng():
        torch.manual_seed(5)
        lm = Checkpoint.from_config(config, tokenizer, "causal")
    text = " apples are green"
    plain = text_surprisals(lm, text)
    corrected = text_surprisals(lm, text, word_initial=starts)
    assert plain.words == corrected.words == ("apples", "are", "green")
    assert sum(plain.lengths) == len(tokenizer.encode(text, add_special_tokens=False))
    difference = (corrected.surprisal.sum() + corrected.stop) - (
        plain.surprisal.sum() + plain.stop
    )
    assert difference.item() == pytest.approx(
        -marks(corrected.profile)[0].item(), abs=1e-4
    )
    # Without the leading space the first word carries no boundary marker.
    with pytest.raises(ValueError, match="only word-initial token"):
        text_surprisals(lm, text.strip(), word_initial=starts)
