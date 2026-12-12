# Whose response should the policy prefer?

For each preference pair we need a prompt, a preferred continuation, and
a rejected continuation. Here an annotator prefers *are laughing* to
*is laughing* after *the children*. The [preference objective](../objectives.qvr.md)
compares the log odds of the two responses under the policy with the
corresponding log odds under a reference checkpoint.
For each response, the checkpoint helper takes the mean of its token
log probabilities for identity preference optimization (IPO) and their
sum for direct preference optimization (DPO).
[Preference losses](https://huggingface.co/docs/trl/en/dpo_trainer)

```python
from qvr_lm import Checkpoint
from qvr_lm.objectives import optimize
from qvr_lm.post_training import preference_criterion

source = "roneneldan/TinyStories-1M"
revision = "77f1b168e219585646439073245fe87e56b3023e"
policy = Checkpoint.from_pretrained(source, revision=revision)
reference = Checkpoint.from_pretrained(source, revision=revision)
pair = (["the children"], [" are laughing"], [" is laughing"])

def preference(model, batch):
    return preference_criterion(policy, reference, *batch, beta=0.1)

losses = optimize(policy.model, [pair], preference, learning_rate=1e-5)
```

At initialization, two copies of the same model give a DPO loss of
$\log 2$ even when the model assigns very different probabilities to the
two responses. If the odds in favor of the preferred continuation
double relative to the reference, the loss decreases.

```qvr
import lm.objectives as O
```

```qvr
test "doubling the preference odds reduces the DPO loss" [numbers=float64] =
    expect O.dpo(-2.0, -5.0, -2.0, -5.0, 1.0) == 0.69314718056 within 0.000001
    expect O.dpo(-2.0, -5.0, -2.69314718056, -5.0, 1.0) == 0.40546510811 within 0.000001
```

Some annotations identify a single response as desirable or undesirable.
For these data, `kto_loss` takes the policy and reference scores for that
response, its Boolean label, and a separate estimate of the reference KL
obtained from mismatched prompt–response pairs. The model-facing
`binary_feedback_criterion` constructs this estimate by rotating the
responses by one place across a batch of prompts. An alternative use of
paired judgments is to learn a scalar reward from `RewardModel.loss`,
which scores the chosen response against the rejected response. The same
loss accepts a judgment from a human annotator or from a model serving
as a judge. [KTO](https://huggingface.co/docs/trl/en/kto_trainer) and
[reward modeling](https://huggingface.co/docs/trl/en/reward_trainer)

## Sampling responses during training

When a reward depends on a response the model generates, we can sample
several responses to each prompt and evaluate them with the same reward
function. Consider a task whose reward is one when the continuation
contains *cat*. The behavior log probabilities in the rollout record
which probability each sampled token had when it was drawn, including
the end token when it occurred before the length limit.

```python
from qvr_lm.post_training import sample_group, group_criterion

policy.model.eval()
group = sample_group(policy, ["The animal was a"], samples=8, limit=12,
                     reward=lambda prompt, response: float("cat" in response.lower()))

def group_loss(model, rollout):
    return group_criterion(policy, rollout, reference=reference, kl_weight=0.02)

losses = optimize(policy.model, [group, group], group_loss, learning_rate=1e-5)
```

Here the reward measures an outcome of the whole response. Group relative
policy optimization (GRPO) centers these rewards within each prompt and
divides by the population standard deviation. If all eight responses earn
the same reward, their advantages are zero. The reference penalty may still
contribute. For each sampled token with probability ratio
$u=p_{\rm ref}/p_{\rm policy}$, its contribution to the penalty is
$u-1-\log u$, averaged first over tokens in the response and then over
responses. [Shao et al. (2024, eqs. 3–4 and §4.1.2)](https://arxiv.org/abs/2402.03300)

With `method="rloo"`, the mean reward of the other responses to the prompt
provides a leave-one-out baseline for REINFORCE. Draw a fresh group for
each such update. Ahmadian et al. include the reference penalty in each
response's reward before computing the baseline. Here `kl_weight` adds
the token-level penalty above to the loss after the advantages have been
computed. [Ahmadian et al. (2024, §§2.2–2.3)](https://aclanthology.org/2024.acl-long.662/)

A reward can also select the targets for a second round of supervised
training. `group.best_responses()` retains the highest-reward sampled
response for each prompt, including the sampled token IDs and the prompt
mask. In the event of a tie, the earliest sample enters the batch.
Passing this batch to `TokenTrainer.step` fits the selected responses
by maximum likelihood. With two samples and unequal rewards, this update
trains only on the winner, while RLOO uses both samples, weighting their
log probability gradients by reward differences of opposite sign.
[Ahmadian et al. (2024, §2.4 and app. C)](https://aclanthology.org/2024.acl-long.662/)

Proximal policy optimization (PPO) can instead estimate the expected
return from each prefix. The critic below reads the actor's hidden state
before the sampled token. The terminal reward occurs at the last sampled
token, including when the length limit ends a response. We hold the old
values, returns, and behavior probabilities fixed across the two updates.

```python
from qvr_lm.post_training import ActorCritic, ppo_targets, ppo_criterion

actor_critic = ActorCritic(policy).eval()
rollout = sample_group(policy, ["The animal was a"], samples=4, limit=12,
                       reward=lambda prompt, response: float("cat" in response.lower()))
targets = ppo_targets(actor_critic, rollout, reference=reference, kl_weight=0.02)
losses = optimize(actor_critic, [targets, targets], ppo_criterion, learning_rate=1e-5)
```

## Learning from a teacher

When the teacher provides a probability for every next token, the student
can fit that distribution even at positions where the two models agree
on the most probable token. The call `distill(student, teacher, batch,
temperature=2.0, hard_weight=0.2)` assigns weight 0.2 to the observed
target loss and 0.8 to the temperature-scaled divergence. This criterion
requires common token IDs. A teacher that returns only text can generate
targets for the student's supervised trainer, which tokenizes them with
the student's own vocabulary. The decoding rule then determines which
distribution the student observes. For instance, Kim and Rush trained on
the translation at the top of the teacher's beam, an approximation to
the mode of its distribution over complete translations. Sampling from
the teacher would give different weights to the alternatives.
[Kim and Rush (2016, §§3.1–3.2)](https://aclanthology.org/D16-1139/)
and [PyTorch knowledge distillation](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
