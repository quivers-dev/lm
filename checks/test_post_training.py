from copy import deepcopy

import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

from qvr_lm.objectives import optimize
from qvr_lm.post_training import (
    ActorCritic,
    distill,
    group_criterion,
    ppo_criterion,
    ppo_targets,
    preference_criterion,
    sample_group,
)
from qvr_lm.rewards import RewardModel


@pytest.mark.parametrize("task", ["causal", "seq2seq"])
@pytest.mark.parametrize("method", ["dpo", "ipo", "hinge"])
def test_preference_updates_and_reference_is_frozen(make_lm, task, method):
    policy = make_lm(task)
    ref = deepcopy(policy)
    data = (["the child"], ["slept"], ["fell asleep"])

    def loss(_, batch):
        return preference_criterion(policy, ref, *batch, beta=0.5, method=method)

    history = optimize(policy.model, [data] * 4, loss, learning_rate=0.01)
    assert min(history[1:]) < history[0]
    assert all(p.grad is None for p in ref.model.parameters())


def test_reward_model_fits_pair_and_reloads(make_lm, tokenizer, tmp_path):
    cfg = BertConfig(
        vocab_size=10,
        hidden_size=12,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_labels=1,
        pad_token_id=0,
        hidden_dropout_prob=0,
        attention_probs_dropout_prob=0,
    )
    torch.manual_seed(2)
    reward = RewardModel(BertForSequenceClassification(cfg), tokenizer)
    pair = (["the child", "child"], ["slept", "slept"], ["fell asleep", "fell"])
    history = optimize(
        reward.model,
        [pair] * 6,
        lambda _, batch: reward.loss(*batch),
        learning_rate=0.01,
    )
    assert min(history[1:]) < history[0]
    reward.model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    restored = RewardModel.from_pretrained(tmp_path, local_files_only=True)
    torch.testing.assert_close(
        reward.scores("the child", "slept"), restored.scores("the child", "slept")
    )


def test_distillation_fits_student_only(make_lm):
    student = make_lm("causal")
    teacher = deepcopy(student)
    with torch.no_grad():
        teacher.model.get_output_embeddings().weight[7].add_(
            torch.linspace(-0.3, 0.3, 12)
        )
    batch = student.batch(["the child slept", "the child"])

    def loss(_, current):
        return distill(student, teacher, current, temperature=2.0, hard_weight=0.1)

    history = optimize(student.model, [batch] * 5, loss, learning_rate=0.005)
    assert min(history[1:]) < history[0]
    assert all(p.grad is None for p in teacher.model.parameters())
    with pytest.raises(ValueError, match="share a task"):
        distill(student, make_lm("masked"), batch)


def test_group_sampling_and_actor_critic(make_lm):
    policy = make_lm("causal")
    ref = deepcopy(policy)
    policy.model.eval()

    def draw():
        return sample_group(
            policy,
            ["child", "the child"],
            lambda p, r: float(len(r)),
            samples=4,
            limit=4,
            generator=torch.Generator().manual_seed(33),
        )

    rollout = draw()
    assert rollout.completions == draw().completions
    assert rollout.rewards.shape == (2, 4)
    logps, mask = policy.log_probs(rollout.batch)
    torch.testing.assert_close(
        logps[mask], rollout.behavior_log_probs[mask], rtol=1e-5, atol=1e-6
    )
    assert set(rollout.rewards.flatten().tolist()) == set(map(len, rollout.completions))
    assert torch.isfinite(group_criterion(policy, rollout, method="rloo"))
    before = logps.detach().clone()
    optimize(
        policy.model,
        [rollout],
        lambda _, group: group_criterion(policy, group, reference=ref, kl_weight=0.01),
        learning_rate=0.01,
    )
    assert not torch.equal(policy.log_probs(rollout.batch)[0], before)
    with pytest.raises(ValueError, match="fresh group"):
        group_criterion(policy, rollout, method="rloo")
    ac = ActorCritic(policy).eval()
    fresh = draw()
    targets = ppo_targets(ac, fresh, reference=ref, kl_weight=0.03)
    old_values = ac.value_head.weight.detach().clone()
    history = optimize(ac, [targets] * 2, ppo_criterion, learning_rate=0.002)
    assert all(torch.isfinite(torch.tensor(history)))
    assert not targets.advantages.requires_grad and not targets.returns.requires_grad
    assert not torch.equal(ac.value_head.weight, old_values)


def test_lora_only_updates_adapters_and_reloads(make_lm, tmp_path):
    from peft import LoraConfig

    base = make_lm("causal")
    original = deepcopy(base)
    from qvr_lm import TokenTrainer

    model = base.with_adapter(
        LoraConfig(
            r=2,
            lora_alpha=4,
            fan_in_fan_out=True,
            target_modules=["c_attn"],
            task_type="CAUSAL_LM",
        )
    )
    fixed = {
        name: p.detach().clone()
        for name, p in model.model.named_parameters()
        if not p.requires_grad
    }
    batch = model.batch("the child", targets="slept")
    TokenTrainer(model, learning_rate=0.01).step(batch)
    for name, p in model.model.named_parameters():
        if name in fixed:
            assert torch.equal(p, fixed[name])
    model.save(tmp_path)
    restored = original.load_adapter(tmp_path, local_files_only=True)
    torch.testing.assert_close(model.score(batch)[0], restored.score(batch)[0])
    assert not torch.equal(restored.score(batch)[0], make_lm("causal").score(batch)[0])


def test_unpaired_feedback_and_best_of_n(make_lm):
    from qvr_lm.post_training import binary_feedback_criterion
    from qvr_lm import TokenTrainer

    policy = make_lm("causal")
    reference = deepcopy(policy)
    data = (["the child", "child"], ["slept", "fell"], [True, False])
    before = binary_feedback_criterion(policy, reference, *data)
    assert before.item() == pytest.approx(0.5)
    before.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in policy.model.parameters()
    )
    group = sample_group(
        policy,
        data[0],
        lambda _, s: float(len(s)),
        samples=3,
        limit=3,
        generator=torch.Generator().manual_seed(99),
    )
    chosen = group.best_responses()
    for i, row in enumerate(chosen.labels):
        j = i * 3 + group.rewards[i].argmax().item()
        assert torch.equal(row, group.batch.labels[j])
    assert TokenTrainer(policy).step(chosen) > 0
