# What information does a preference provide?

Suppose that two continuations of *the children* are available for the same
prompt and that an annotator prefers *are laughing* to *is laughing*. We
can use this judgment to estimate (i) a reward for each continuation or
(ii) the change in each continuation's log probability relative to a fixed
language model. When the policy itself generates the continuations, the
[feedback experiments](examples/feedback.qvr.md) compare each reward
with those of other samples from the same prompt.

## Two responses to the same prompt

Under a Bradley–Terry reward model, the log odds of the observed preference
equal the reward of the preferred continuation minus that of the other.
This model assigns a preference probability of one half, and thus a
negative log likelihood of $\log 2$ nats, whenever the two rewards coincide.
Since adding the same constant to both rewards leaves the likelihood
unchanged, these judgments constrain the relative rewards of the continuations
compared at that prompt. [Rafailov et al. (2023, §§3, 5.1)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)
and [TRL reward model objective](https://huggingface.co/docs/trl/en/reward_trainer#computing-the-loss)

```qvr
export define pair_loss(chosen : Real, rejected : Real) : Real !{} =
    return softplus(rejected - chosen)
```

```qvr
test "reward differences determine the preference likelihood" [numbers=float64] =
    expect pair_loss(4.0, 4.0) == 0.6931471805599453 within 0.0000001
    expect pair_loss(-1000.0, 0.0) == 1000.0 within 0.0000001
    expect pair_loss(50.0, 0.0) > 0.0
```

For direct preference optimization (DPO), we score each completion twice,
once under the policy we are fitting and once under a reference policy.
The derivation takes the probability of a complete response to a given
prompt. For an autoregressive checkpoint, the helper sums the conditional
log probabilities of the target token IDs. A causal checkpoint scores the
continuation through its last provided token. To include the probability
of stopping there, include the end token in the target. If training
increases the preferred completion's score by two nats and the other by
one nat, the margin increases by one nat. The coefficient $\beta>0$
scales this margin before we compute the preference loss. This substitution
works because the prompt-dependent normalizer in the reward for one
completion cancels the same term in the reward for the other.
[Rafailov et al. (2023, eqs. 5–7)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)
and [TRL preference losses](https://huggingface.co/docs/trl/en/dpo_trainer#loss-types)

```qvr
export define preference_margin(chosen : Real, rejected : Real, ref_chosen : Real, ref_rejected : Real) : Real !{} =
    return (chosen - ref_chosen) - (rejected - ref_rejected)

export define dpo(chosen : Real, rejected : Real, ref_chosen : Real, ref_rejected : Real, beta : Real) : Real !{} =
    let gap <- preference_margin(chosen, rejected, ref_chosen, ref_rejected)
    pair_loss(beta * gap, 0.0)
```

The same comparison applies to competing strings whenever we can evaluate
their log probabilities directly. For a model with a differentiable
`log_mass`, `fit_preferences` takes batches of preferred and rejected
strings and a fixed reference that assigns positive probability to both.
The [string distribution example](examples/distribution.qvr.md) uses
this interface for a model with finite support.

Identity preference optimization (IPO) fits the margin to a finite
target, $1/(2\beta)$, by least squares, so a margin above that target
incurs a loss even when the model orders the two responses correctly.
The original derivation treats each response as a single action, whose log
probability the scalar operation below accepts directly. The checkpoint
helper implements a length-normalized variant by taking the mean token log
probability of each response. [Gheshlaghi Azar et al. (2024, §5.2)](https://proceedings.mlr.press/v238/gheshlaghi-azar24a.html)

```qvr
export define ipo(chosen : Real, rejected : Real, ref_chosen : Real, ref_rejected : Real, beta : Real) : Real !{} =
    let gap <- preference_margin(chosen, rejected, ref_chosen, ref_rejected)
    let residual = gap - 0.5 / beta
    return residual * residual
```

```qvr
test "a finite preference margin can minimize IPO" [numbers=float64] =
    expect preference_margin(-2.0, -4.0, -4.0, -5.0) == 1.0 within 0.0000001
    expect dpo(-2.0, -4.0, -4.0, -5.0, 1.0) == 0.3132616875 within 0.0000001
    expect ipo(-2.0, -4.0, -4.0, -5.0, 0.5) == 0.0 within 0.0000001
```

Some annotation protocols elicit a binary judgment of a single response.
Kahneman–Tversky optimization (KTO) compares that response's log probability
ratio to an estimate of the divergence between policy and reference. Pass
this estimate to `kto_loss` separately. The checkpoint helper pairs each
prompt with the next response in the batch, takes the mean log probability
ratio, and uses zero when that mean is negative. This gives a shared,
biased estimate of the reference point, which we hold fixed during the
update. The loss decreases as the log ratio of a desirable response rises
above this point or that of an undesirable response falls below it.
[Ethayarajh et al. (2024, §4.1)](https://arxiv.org/abs/2402.01306v5)
and [TRL KTO loss](https://huggingface.co/docs/trl/en/kto_trainer#computing-the-loss)

## Comparing actions sampled by a policy

A policy that generates several continuations of the same prompt may
receive a reward for each, for instance from a human judge, a learned
reward model, or a program that checks the answer. With REINFORCE leave-one-out
(RLOO), the advantage of a continuation is its reward minus the mean
reward of the other continuations of that prompt. For independent draws,
this baseline depends on the prompt while remaining independent of the
particular response whose score we differentiate.
[Ahmadian et al. (2024, §§2.2–2.3)](https://aclanthology.org/2024.acl-long.662/)

For a [distribution on complete strings](distribution.qvr.md),
`fit_rewards` draws a fresh group with the model's `sample` method at
each update and differentiates its `log_mass` for each draw. Thus a model
that marginalizes over several ways to generate a string can use the
reward of that string directly.

With outcome supervision, group relative policy optimization (GRPO) assigns
every token in a sampled response the same advantage. We subtract the
mean reward for that prompt and divide by the within-group standard
deviation. When all the rewards coincide, `group_advantages` returns
zero for every response. [Shao et al. (2024, §4.1.2)](https://arxiv.org/abs/2402.03300)
and [GRPO reward normalization](https://huggingface.co/docs/trl/en/grpo_trainer)

Once the policy has changed, an action it previously sampled can have
a different probability. Proximal policy optimization (PPO) uses the ratio
of the new probability to the sampling probability. For positive
advantage the clipped criterion stops crediting increases above
$1+\epsilon$. For negative advantage it stops crediting decreases below
$1-\epsilon$. Here `ratio` is positive and $0\leq\epsilon<1$.
[Schulman et al. (2017, §3)](https://arxiv.org/abs/1707.06347)
and [PPO clipping](https://spinningup.openai.com/en/latest/algorithms/ppo.html#key-equations)

```qvr
export define clipped_gain(ratio : Real, advantage : Real, epsilon : Real) : Real !{} =
    let bounded = select(ratio < 1.0 - epsilon, 1.0 - epsilon, select(ratio > 1.0 + epsilon, 1.0 + epsilon, ratio))
    let gain = ratio * advantage
    let clipped = bounded * advantage
    return select(gain < clipped, gain, clipped)
```

```qvr
test "the sign of the advantage determines which ratio is clipped" [numbers=float64] =
    expect clipped_gain(1.5, 2.0, 0.2) == 2.4 within 0.0000001
    expect clipped_gain(0.5, -2.0, 0.2) == -1.6 within 0.0000001
    expect clipped_gain(1.5, -2.0, 0.2) == -3.0 within 0.0000001
```

For a policy with a learned critic, `generalized_advantages` takes the
reward and the critic's estimate at each sampled action. If $V_t$ is
the value of the prefix before token $t$, the one-step prediction error
is $\delta_t=r_t+\gamma V_{t+1}-V_t$. Generalized advantage
estimation weights the error $k$ steps in the future by
$(\gamma\lambda)^k$. At $\lambda=0$, only the current error enters
the estimate. [Schulman et al. (2016, eqs. 16–18)](https://arxiv.org/abs/1506.02438)

At the end of a completed response the next state has value zero.
If sampling stops at a length limit, pass the estimated value of the
state after the last action as `bootstrap`. The function returns both the advantages used by
`policy_loss` and the return targets used by `value_loss`.

Completions can differ in length even when they follow the same prompt.
For `policy_loss`, `reduction="sequence"` gives each completion equal
weight after averaging over its selected tokens, while `reduction="token"`
gives each selected token equal weight in the batch. For the on-policy
RLOO estimate, `reinforce_loss` multiplies the *sum* of the selected log
probabilities by the completion's advantage before averaging over responses.

## Fitting a scalar criterion

A loss may depend on quantities that are already available when training
begins, such as the reference scores for both continuations in a
preference pair. Others, including the corresponding scores under the
current policy, must be recomputed for each update. The Python function
`qvr_lm.objectives.optimize` takes a model, an iterable of batches, and a
function of the model and the current batch returning a scalar loss. The
following program assigns the negative of that loss as the log weight
of one run, so minimizing the negative log weight in Quivers takes a
gradient step on the criterion.

```qvr
object LossInput : Real 1
program minimize(cost : Real) : LossInput -> LossInput
    score criterion = -cost
    return cost
export minimize
```

For instance, a reward model might score each response with a linear
function of two features. The rows of `chosen` and `rejected` below are
paired by prompt, so the reward difference in the first row depends on
the difference between the first and second coefficients.

```python
import torch
from qvr_lm.objectives import optimize, pairwise_reward_loss

scorer = torch.nn.Linear(2, 1, bias=False)
chosen = torch.tensor([[1., 0.], [2., 1.]])
rejected = torch.tensor([[0., 1.], [1., 1.]])

def preference_batch(scorer, pair):
    chosen, rejected = pair
    return pairwise_reward_loss(scorer(chosen)[:, 0], scorer(rejected)[:, 0])

losses = optimize(scorer, [(chosen, rejected)] * 4, preference_batch)
```

In token-level distillation, the observed target at a position is the
teacher's distribution over the vocabulary. The corresponding Python loss
computes the forward Kullback–Leibler divergence from teacher to student
at each selected position. Both distributions use temperature $T$, and
the loss multiplies this divergence by $T^2$ to compensate for the
dependence of the gradient on temperature. This comparison requires the
same token at each vocabulary index and the same conditioning context for
both distributions. [Hinton, Vinyals, and Dean (2015, §2)](https://arxiv.org/abs/1503.02531)
and
[Temperature-scaled distillation in PyTorch](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
