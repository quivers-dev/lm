# What information does a preference provide?

Suppose that two continuations of *the children* are available for the
same prompt and that an annotator prefers *are laughing* to *is
laughing*. The judgment does not say how probable either continuation
should be. It constrains only their relative standing, and it can be used
to estimate (i) a scalar reward for each continuation or (ii) a change in
each continuation's log probability relative to a fixed reference model.
A reward for a response that the policy itself sampled is a different
kind of observation again: it says how good one draw was, and learning
from it requires comparing the draw with others.

This module defines the scalar losses for these observations in QVR and
describes the tensor-valued versions in
[`qvr_lm.objectives`](../qvr_lm/objectives.py). We take paired
preferences first, then binary feedback on single responses, then rewards
on sampled responses, and finally the trainer that minimizes any
differentiable scalar, with token-level distillation as an instance. The
[feedback experiments](examples/feedback.qvr.md) apply each loss to a
checkpoint.

## Two responses to the same prompt

Under the
[Bradley–Terry model](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model)
([Bradley and Terry, 1952](https://doi.org/10.1093/biomet/39.3-4.324)), each response $y$ to a prompt
$x$ has a reward $r(x,y)$ and the chosen response $y_c$ is preferred to
the rejected one $y_r$ with probability

$$P(y_c\succ y_r\mid x)=\sigma\bigl(r(x,y_c)-r(x,y_r)\bigr),\qquad \sigma(u)=\frac{1}{1+e^{-u}}.$$

The negative log likelihood of an observed preference is thus the
softplus of the reward difference with its sign reversed,
$\log(1+e^{\,r_r-r_c})$. It equals $\log 2$ nats when the rewards
coincide. Adding a constant to both rewards leaves it unchanged, so
preference judgments identify rewards only up to a prompt-dependent
shift ([Rafailov et al., 2023](https://doi.org/10.48550/arXiv.2305.18290)).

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

*Direct preference optimization* (DPO) removes the explicit reward. For a
policy $\pi_\theta$ and a fixed reference $\pi_{\mathrm{ref}}$,
[Rafailov et al. (2023)](https://doi.org/10.48550/arXiv.2305.18290) show that the reward
$r(x,y)=\beta\log\bigl(\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)\bigr)$,
up to a term that depends on the prompt alone, is the one for which
$\pi_\theta$ is optimal under a penalty on its divergence from the
reference. The prompt-dependent term cancels in the difference, leaving
the *preference margin*

$$\Delta=\bigl[\log\pi_\theta(y_c\mid x)-\log\pi_{\mathrm{ref}}(y_c\mid x)\bigr]-\bigl[\log\pi_\theta(y_r\mid x)-\log\pi_{\mathrm{ref}}(y_r\mid x)\bigr]$$

and the loss

$$\mathcal{L}_{\mathrm{DPO}}=-\log\sigma(\beta\Delta)=\log\bigl(1+e^{-\beta\Delta}\bigr),\qquad\beta>0.$$

If training raises the preferred completion's log probability by two
nats and the other's by one, the margin increases by one nat. The
derivation takes $\pi(y\mid x)$ to be the probability of a complete
response. For an autoregressive checkpoint, the Python helper sums the
conditional log probabilities of the target tokens, and the target must
include the end token for the probability of stopping to be part of the
score.

```qvr
export define preference_margin(chosen : Real, rejected : Real, ref_chosen : Real, ref_rejected : Real) : Real !{} =
    return (chosen - ref_chosen) - (rejected - ref_rejected)

export define dpo(chosen : Real, rejected : Real, ref_chosen : Real, ref_rejected : Real, beta : Real) : Real !{} =
    let gap <- preference_margin(chosen, rejected, ref_chosen, ref_rejected)
    pair_loss(beta * gap, 0.0)
```

The same comparison applies to any two strings whose log probabilities
can be evaluated. For a model with a differentiable `log_mass`,
[`fit_preferences`](distribution.qvr.md#fitting-a-user-defined-distribution)
takes batches of preferred and rejected strings and a fixed reference
that assigns positive probability to both. It also accepts
`method="hinge"`, which replaces the logistic loss with
$\max(0,\,1-\beta\Delta)$ and so stops updating a pair once its scaled
margin reaches one.

A potential worry about DPO is that its loss decreases without bound in
$\Delta$, so that a single pair can keep pulling the policy away from the
reference. *Identity preference optimization* (IPO) instead regresses the
margin onto a finite target
([Gheshlaghi Azar et al., 2024](https://doi.org/10.48550/arXiv.2310.12036)):

$$\mathcal{L}_{\mathrm{IPO}}=\Bigl(\Delta-\frac{1}{2\beta}\Bigr)^{2}.$$

A margin above the target thus incurs a loss even when the model orders
the two responses correctly. The original derivation treats each response
as a single action, whose log probability the scalar operation below
accepts directly. The checkpoint helper implements a length-normalized
variant by taking the mean token log probability of each response, and
the two coincide only for responses of one token.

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

## A judgment of a single response

Some annotation protocols elicit a binary judgment of one response and
no comparison. *Kahneman–Tversky optimization* (KTO) compares the log
ratio $\rho=\log\bigl(\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)\bigr)$
of that response with a reference point $z_0\geq 0$, an estimate of the
divergence between policy and reference
([Ethayarajh et al., 2024](https://doi.org/10.48550/arXiv.2402.01306)). With weights
$\lambda_D,\lambda_U>0$, the Python function `kto_loss` averages

$$\ell(x,y)=\begin{cases}\lambda_D\bigl(1-\sigma(\beta(\rho-z_0))\bigr) & \text{if } y \text{ is desirable,}\\ \lambda_U\bigl(1-\sigma(\beta(z_0-\rho))\bigr) & \text{if } y \text{ is undesirable.}\end{cases}$$

The loss thus decreases as the log ratio of a desirable response rises
above the reference point or that of an undesirable response falls below
it, and it saturates in both directions. The caller passes the estimate
of $z_0$ separately, and it is clamped at zero and held fixed during the
update. The checkpoint helper obtains it by pairing each prompt with the
next response in the batch and taking the mean log ratio of these
mismatched pairs, a shared and biased estimate.

## Comparing responses sampled by a policy

A policy that generates several continuations $y_1,\ldots,y_K$ of the
same prompt may receive a reward $R_i$ for each, for instance from a
human judge, a learned reward model, or a program that checks the answer.
The score-function estimator of the gradient of the expected reward
weights each $\nabla_\theta\log\pi_\theta(y_i\mid x)$ by its reward
([Williams, 1992](https://doi.org/10.1007/BF00992696)), and subtracting a baseline that does
not depend on $y_i$ reduces its variance without biasing it.

**Leave-one-out.** With REINFORCE leave-one-out (RLOO), the baseline is
the mean reward of the other continuations
([Ahmadian et al., 2024](https://doi.org/10.18653/v1/2024.acl-long.662)):

$$A_i=R_i-\frac{1}{K-1}\sum_{j\neq i}R_j.$$

For independent draws this baseline depends on the prompt and on the
other responses but not on $y_i$. The Python `reinforce_loss` multiplies
the *sum* of the selected token log probabilities of each response by
its advantage before averaging over responses. For a
[distribution on complete strings](distribution.qvr.md#fitting-a-user-defined-distribution),
`fit_rewards` applies the same estimator to fresh draws from the model's
own `sample` method, so that a model that marginalizes over several ways
of generating a string can use the reward of that string directly.

**Group normalization.** With outcome supervision, group relative policy
optimization (GRPO) gives every token of a sampled response the same
advantage, the reward standardized within its prompt
([Shao et al., 2024](https://doi.org/10.48550/arXiv.2402.03300)):

$$A_i=\frac{R_i-\bar R}{\mathrm{sd}(R)},\qquad \bar R=\frac{1}{K}\sum_j R_j,$$

with the population standard deviation. When all the rewards coincide,
`group_advantages` returns zero for every response.

**Clipping.** Once the policy has changed, a response it sampled earlier
has a different probability. Proximal policy optimization (PPO) reweights
by the ratio $u=\pi_\theta(a)/\pi_{\mathrm{old}}(a)$ of the new
probability of an action to its sampling probability and maximizes the
clipped surrogate ([Schulman et al., 2017](https://doi.org/10.48550/arXiv.1707.06347))

$$g(u,A)=\min\bigl(u\,A,\ \mathrm{clip}(u,\,1-\epsilon,\,1+\epsilon)\,A\bigr),\qquad 0\leq\epsilon<1.$$

For a positive advantage the surrogate stops crediting increases of the
ratio above $1+\epsilon$, and for a negative advantage it stops crediting
decreases below $1-\epsilon$. Movement in the unfavorable direction is
never clipped.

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

**Advantages from a critic.** For a policy with a learned value function,
`generalized_advantages` takes the reward $r_t$ and the critic's estimate
$V_t$ of the value of the prefix before token $t$. With the one-step
prediction error $\delta_t=r_t+\gamma V_{t+1}-V_t$, generalized advantage
estimation ([Schulman et al., 2016](https://doi.org/10.48550/arXiv.1506.02438)) forms

$$\hat A_t=\sum_{k\geq 0}(\gamma\lambda)^{k}\,\delta_{t+k},$$

which reduces to the one-step error at $\lambda=0$ and to the discounted
return minus the value at $\lambda=1$. At the end of a completed response
the next state has value zero. If sampling stopped at a length limit, the
caller passes the estimated value of the state after the last action as
`bootstrap`. The function returns the advantages used by `policy_loss`
and the return targets $\hat A_t+V_t$ used by `value_loss`, which is half
the mean squared error of the critic, optionally clipped around its
earlier predictions.

Completions can differ in length even when they follow the same prompt.
For `policy_loss`, `reduction="sequence"` gives each completion equal
weight after averaging over its selected tokens, while
`reduction="token"` gives each selected token equal weight in the batch.

## Fitting a scalar criterion

Every loss above is a differentiable scalar computed from a model and a
batch. Some of its inputs are available before training begins, such as
the reference scores of a preference pair. Others, such as the scores
under the current policy, must be recomputed at each update. The Python
function `qvr_lm.objectives.optimize` takes a model, an iterable of
batches, and a function of the model and the current batch that returns
the loss.

The program below is how that loss reaches Quivers. It has no latent
sites and contributes $-\mathrm{cost}$ as the log weight of one run, so
the negative evidence lower bound that the
[stochastic variational inference](https://quivers.dev/guides/inference-svi/)
driver minimizes is the cost itself, and each step is a gradient step on
the criterion.

```qvr
object LossInput : Real 1
program minimize(cost : Real) : LossInput -> LossInput
    score criterion = -cost
    return cost
export minimize
```

For instance, a reward model might score each response with a linear
function of two features. The rows of `chosen` and `rejected` below are
paired by prompt, and the loss is the mean Bradley–Terry negative log
likelihood over the pairs.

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

**Distillation.** In token-level distillation, the target at a position
is the teacher's entire distribution over the vocabulary. With student
logits $z^{S}$, teacher logits $z^{T}$, and a temperature $\tau>0$, the
Python `distillation_loss` averages over the selected positions

$$\tau^{2}\,\mathrm{KL}\bigl(\mathrm{softmax}(z^{T}/\tau)\ \big\|\ \mathrm{softmax}(z^{S}/\tau)\bigr),$$

the forward
[Kullback–Leibler divergence](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)
([Kullback and Leibler, 1951](https://doi.org/10.1214/aoms/1177729694)) from teacher to student. The
factor $\tau^2$ compensates for the $1/\tau^2$ scaling of the gradient
with temperature ([Hinton et al., 2015](https://doi.org/10.48550/arXiv.1503.02531)). The comparison
requires the same token at each vocabulary index and the same
conditioning context for both distributions.

The [feedback experiments](examples/feedback.qvr.md) run these losses on
a checkpoint, the [distribution module](distribution.qvr.md) applies the
paired and listwise forms to whole-string models, and the
[likelihood module](likelihood.qvr.md) gives the supervised observation
with which a preference-trained policy is usually initialized.

## References

- Ahmadian, A., Cremer, C., Gallé, M., Fadaee, M., Kreutzer, J., Pietquin, O., Üstün, A., & Hooker, S. (2024). Back to basics: Revisiting REINFORCE-style optimization for learning from human feedback in LLMs. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 12248–12267. [doi:10.18653/v1/2024.acl-long.662](https://doi.org/10.18653/v1/2024.acl-long.662)
- Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324–345. [doi:10.1093/biomet/39.3-4.324](https://doi.org/10.1093/biomet/39.3-4.324)
- Ethayarajh, K., Xu, W., Muennighoff, N., Jurafsky, D., & Kiela, D. (2024). KTO: Model alignment as prospect theoretic optimization. In *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235. [doi:10.48550/arXiv.2402.01306](https://doi.org/10.48550/arXiv.2402.01306)
- Gheshlaghi Azar, M., Rowland, M., Piot, B., Guo, D., Calandriello, D., Valko, M., & Munos, R. (2024). A general theoretical paradigm to understand learning from human preferences. In *Proceedings of the 27th International Conference on Artificial Intelligence and Statistics*, PMLR 238. [doi:10.48550/arXiv.2310.12036](https://doi.org/10.48550/arXiv.2310.12036)
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. arXiv preprint. [doi:10.48550/arXiv.1503.02531](https://doi.org/10.48550/arXiv.1503.02531)
- Kullback, S., & Leibler, R. A. (1951). On information and sufficiency. *The Annals of Mathematical Statistics*, 22(1), 79–86. [doi:10.1214/aoms/1177729694](https://doi.org/10.1214/aoms/1177729694)
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. In *Advances in Neural Information Processing Systems 36*. [doi:10.48550/arXiv.2305.18290](https://doi.org/10.48550/arXiv.2305.18290)
- Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. In *4th International Conference on Learning Representations*. [doi:10.48550/arXiv.1506.02438](https://doi.org/10.48550/arXiv.1506.02438)
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint. [doi:10.48550/arXiv.1707.06347](https://doi.org/10.48550/arXiv.1707.06347)
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint. [doi:10.48550/arXiv.2402.03300](https://doi.org/10.48550/arXiv.2402.03300)
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696)
