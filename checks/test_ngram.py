from math import inf, log, log10

import pytest

from qvr_lm.ngram import BOS, EOS, UNK, BackoffNGram, fit_kneser_ney

CORPUS = ["a b", "a b", "b a", "a a", "b b"]

# KenLM FullScore on the shared unpruned trigram ARPA fixture, using
# kpu/kenlm@4cb443e60b7bf2c0ddf3c745378f76cb59e254e5.
KENLM_SCORES = [
    (
        "a b",
        True,
        True,
        [
            (-0.3407971263, 2, False),
            (-0.3242598474, 3, False),
            (-0.1627272964, 3, False),
        ],
    ),
    (
        "a c",
        True,
        True,
        [(-0.3407971263, 2, False), (-1.50515008, 1, True), (-0.60206002, 1, False)],
    ),
    ("", True, True, [(-0.9030900002, 1, False)]),
    (
        "b a b",
        False,
        False,
        [
            (-0.5051499605, 1, False),
            (-0.5509074926, 2, False),
            (-0.8519375324, 2, False),
        ],
    ),
    (
        "a a",
        False,
        True,
        [
            (-0.5051499605, 1, False),
            (-0.5509074926, 2, False),
            (-0.1627272964, 3, False),
        ],
    ),
    ("c b", True, False, [(-1.20412004, 1, True), (-0.5051499605, 1, False)]),
]


def test_modified_kn_interpolates_continuation_counts_by_hand():
    model = fit_kneser_ney(iter(CORPUS), order=2)
    # b has 3 distinct predecessors, and there are 8 distinct continuation
    # pairs. The unigram discount mass is 4/8, shared by a, b, EOS, and UNK.
    unigram = (3 - 1.5) / 8 + (4 / 8) / 4
    assert model.score("b", bos=False, eos=False) == pytest.approx(log10(unigram))
    # The context a accounts for five events. Their counts are 1, 2, and 2.
    expected = (2 - 1.0) / 5 + (0.5 + 1.0 + 1.0) / 5 * unigram
    assert model.token_scores("a b", bos=False, eos=False)[1][0] == pytest.approx(
        log10(expected)
    )


@pytest.mark.parametrize("order", (1, 2, 3, 5))
def test_normalized_in_unseen_and_seen_contexts(order):
    model = fit_kneser_ney([*CORPUS, ""], order=order)
    for history in ((), (BOS,), ("a",), (BOS, "b"), ("a", UNK, "a"), ("a", "a", "b")):
        assert sum(
            10 ** model._lookup(history, word)[0] for word in ("a", "b", EOS, UNK)
        ) == pytest.approx(1.0)
    assert model.log_mass("a b") == model.score("a b") * log(10)


def test_arpa_exchange_agrees_with_kenlm(tmp_path):
    model = fit_kneser_ney(CORPUS)
    path = tmp_path / "fit.arpa"
    model.write_arpa(path)
    opened = BackoffNGram.read_arpa(path)
    assert model == opened
    for text, bos, eos, scores in KENLM_SCORES:
        actual = opened.token_scores(text, bos=bos, eos=eos)
        assert len(actual) == len(scores)
        for (value, order, oov), (expected, ref_order, ref_oov) in zip(
            actual, scores, strict=True
        ):
            assert value == pytest.approx(expected, abs=2e-7)
            assert (order, oov) == (ref_order, ref_oov)


def test_import_existing_arpa_with_missing_backoff_and_explicit_zero(tmp_path):
    # ARPA probabilities are already interpolated on seen entries.
    model = BackoffNGram.from_arpa(
        r"""
\data\
ngram 1=4
ngram 2=2
\1-grams:
-99 <s> -0.5
-0.3010299956639812 </s>
-0.6020599913279624 a -0.3
-0.6020599913279624 <unk>
\2-grams:
-0.1 <s> a
-inf a a
\end\
""".splitlines()
    )
    assert model.score("a", eos=False) == -0.1
    assert model.score("a a", eos=False) == -inf
    assert model.score("missing", eos=False) == pytest.approx(-0.5 - log10(4))
    path = tmp_path / "exchanged.arpa"
    model.write_arpa(path)
    assert BackoffNGram.read_arpa(path) == model
    for malformed in (
        "".join(model.arpa_lines()).replace("ngram 2=2", "ngram 2=1"),
        "".join(model.arpa_lines()).replace("-inf", "nan"),
        "".join(model.arpa_lines()).replace("\\end\\", ""),
    ):
        with pytest.raises(ValueError, match="ARPA"):
            BackoffNGram.from_arpa(malformed.splitlines())
