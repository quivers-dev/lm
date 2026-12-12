import pytest
import torch

from qvr_lm import Checkpoint, TokenTrainer, mask_tokens, span_corruption


def training_batch(lm):
    if lm.task == "masked":
        return lm.batch(["the child slept", "child slept"], mask_positions=[[2], [1]])
    return lm.batch(["the child", "child"], targets=["slept", "fell asleep"])


@pytest.mark.parametrize("task", ["causal", "masked", "seq2seq"])
def test_likelihood_and_update_match_transformers(make_lm, tmp_path, task):
    lm = make_lm(task)
    batch = training_batch(lm)
    lm.model.eval()
    native_loss = lm.model(
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        labels=batch.labels,
    ).loss.item()
    summed, counts = lm.score(batch)
    assert -summed.sum().item() / counts.sum().item() == pytest.approx(
        native_loss, rel=2e-6
    )
    trainer = TokenTrainer(lm, learning_rate=0.015)
    losses = trainer.fit([batch] * 5)
    assert losses[0] == pytest.approx(native_loss, rel=2e-6)
    assert losses[-1] < losses[0]
    lm.save(tmp_path)
    restored = Checkpoint.from_pretrained(tmp_path, task, local_files_only=True)
    assert lm.tokenizer.get_vocab() == restored.tokenizer.get_vocab()
    assert torch.equal(lm.score(batch)[0], restored.score(batch)[0])
    if task != "masked":
        assert lm.complete("the child", 3) == restored.complete("the child", 3)
    else:
        assert lm.fill_mask("the child [MASK]") == restored.fill_mask(
            "the child [MASK]"
        )


@pytest.mark.parametrize("task", ["causal", "masked", "seq2seq"])
def test_padding_adds_no_supervision(make_lm, task):
    lm = make_lm(task)
    batch = training_batch(lm)
    totals, counts = lm.score(batch)
    assert totals.shape == (2,)
    assert counts.tolist() == ([1, 1] if task == "masked" else [1, 2])
    if task == "masked":
        single = lm.batch("child slept", mask_positions=[[1]])
    else:
        single = lm.batch("child", targets="fell asleep")
    assert lm.score(single)[0].item() == pytest.approx(totals[-1].item(), abs=1e-6)


def test_causal_alignment_and_ignored_targets(make_lm):
    lm = make_lm("causal")
    data = lm.batch("the child slept")
    supervised = lm.batch("the child", targets="slept")
    values, mask = lm.log_probs(data)
    assert mask.tolist() == [[True, True]]
    assert lm.score(supervised)[0].item() == pytest.approx(values[0, -1].item())
    assert lm.log_probability("the child", "") == 0
    assert lm.log_probability("", "child") < 0
    with pytest.raises(ValueError, match="no supervised tokens"):
        TokenTrainer(lm).step(lm.batch("child"))
    with pytest.raises(ValueError, match="one target"):
        lm.batch(["the", "child"], targets=["slept"])


def test_masked_conditionals_and_corruption(make_lm):
    lm = make_lm("masked")
    sentence = "the child [MASK]"
    p = lm.mask_distribution(sentence)
    assert p.exp().sum().item() == pytest.approx(1, rel=1e-6)
    assert lm.masked_log_probability(sentence, "slept") == p[7].item()
    for text in ("child", "[MASK] [MASK]"):
        with pytest.raises(ValueError, match="exactly one"):
            lm.fill_mask(text)
    with pytest.raises(ValueError, match="one token"):
        lm.masked_log_probability(sentence, "fell asleep")
    with pytest.raises(ValueError, match="positions"):
        lm.batch("child", mask_positions=[[2]])

    def make():
        return mask_tokens(
            lm,
            ["the child [EOS]", "slept"],
            probability=1,
            generator=torch.Generator().manual_seed(12),
        )

    batch = make()
    assert batch.labels.tolist() == [[5, 6, -100], [7, -100, -100]]
    assert torch.equal(batch.input_ids, make().input_ids)


def test_span_corruption_and_chat(make_lm):
    assert span_corruption([1, 2, 3, 4, 5], [(0, 2), (3, 4)], [9, 8, 7], eos=0) == (
        [9, 3, 8, 5, 0],
        [9, 1, 2, 8, 4, 7, 0],
    )
    with pytest.raises(ValueError, match="nonoverlapping"):
        span_corruption([1, 2, 3], [(0, 2), (1, 2)], [9, 8, 7], eos=0)
    lm = make_lm("causal")
    lm.tokenizer.chat_template = (
        "{% for m in messages %}{% if m.role == 'assistant' %}"
        "{% generation %}{{ m.content }}{% endgeneration %}{% else %}{{ m.content }} {% endif %}{% endfor %}"
    )
    batch = lm.chat_batch(
        [
            [
                {"role": "user", "content": "the child"},
                {"role": "assistant", "content": "slept"},
            ]
        ]
    )
    assert batch.labels.tolist() == [[-100, -100, 7]]


def test_mode_and_generation_limits(make_lm):
    lm = make_lm("causal")
    lm.model.train()
    lm.model.get_input_embeddings().eval()
    lm.score(lm.batch("the child"))
    assert lm.model.training and not lm.model.get_input_embeddings().training
    assert lm.complete("child", 0) == ""
    with pytest.raises(ValueError, match="limit"):
        lm.complete("child", -1)
    with pytest.raises(ValueError, match="use fill_mask"):
        make_lm("masked").complete("child")


def test_terminated_strings_include_all_stop_mass(make_lm):
    lm = make_lm("causal")
    lm.model.eval()

    def pos(prefix):
        return (
            lm.model(input_ids=torch.tensor([[2, *prefix]]))
            .logits[0, -1]
            .softmax(-1)
            .detach()
        )

    stops = [0, 3]
    p0 = pos([])
    assert lm.terminated_log_probability([], stops=stops) == pytest.approx(
        p0[stops].sum().log().item()
    )
    expected = p0[5] * pos([5])[6] * pos([5, 6])[stops].sum()
    assert lm.terminated_log_probability([5, 6], stops=stops) == pytest.approx(
        expected.log().item()
    )
    with pytest.raises(ValueError, match="stop token"):
        lm.terminated_log_probability([5, 3])
    with pytest.raises(ValueError, match="masked_log_probability"):
        make_lm("masked").log_probability("the [MASK]", "child")
