# Whose response should the policy prefer?

Feedback about a model's responses arrives in several forms: a preferred
and a rejected response to the same prompt, a judgment of one response,
a reward computed from a sampled response, or the predictions of another
model. Each form supports a different [objective](../objectives.qvr.md).
This example takes them in that order: paired preferences and single
judgments first, then rewards on sampled responses, then a teacher.

For a preference pair we need a prompt $x$, a preferred continuation
$y^{+}$, and a rejected continuation $y^{-}$. Here an annotator prefers
*are laughing* to *is laughing* after *the children*. The preference
objectives compare the log odds of the two responses under the policy
$\pi_\theta$ with the same log odds under a reference checkpoint
$\pi_{\mathrm{ref}}$,

$$\Delta=\log\frac{\pi_\theta(y^{+}\mid x)}{\pi_\theta(y^{-}\mid x)}-\log\frac{\pi_{\mathrm{ref}}(y^{+}\mid x)}{\pi_{\mathrm{ref}}(y^{-}\mid x)}.$$

Direct preference optimization (DPO; [Rafailov et al., 2023](https://doi.org/10.48550/arXiv.2305.18290))
minimizes $-\log\sigma(\beta\Delta)$ with each response scored by the
sum of its token log probabilities. Identity preference optimization
(IPO; [Azar et al., 2024](https://doi.org/10.48550/arXiv.2310.12036)) instead regresses $\Delta$ toward
a fixed margin, and the checkpoint helper scores each response by the
mean of its token log probabilities for that loss. The
[TRL documentation](https://huggingface.co/docs/trl/en/dpo_trainer)
describes the same conventions.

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

When the policy and the reference are two copies of the same model,
$\Delta=0$ and the DPO loss is $\log 2$, however different the
probabilities the model assigns to the two responses. If the odds in
favor of the preferred continuation double relative to the reference,
then $\Delta=\log 2$, and with $\beta=1$ the loss falls to
$-\log\sigma(\log 2)=\log\tfrac{3}{2}$.

```qvr
import lm.objectives as O
```

```qvr
test "doubling the preference odds reduces the DPO loss" [numbers=float64] =
    expect O.dpo(-2.0, -5.0, -2.0, -5.0, 1.0) == 0.69314718056 within 0.000001
    expect O.dpo(-2.0, -5.0, -2.69314718056, -5.0, 1.0) == 0.40546510811 within 0.000001
```

Some annotations identify a single response as desirable or
undesirable. For these data, `kto_loss`
([Ethayarajh et al., 2024](https://doi.org/10.48550/arXiv.2402.01306)) takes the policy and
reference scores for that response, its Boolean label, and a separate
estimate of the divergence from the reference, obtained from mismatched
pairs of prompts and responses. The model-facing
`binary_feedback_criterion` constructs this estimate by rotating the
responses by one place across a batch of prompts; the TRL documentation
[describes the trainer](https://huggingface.co/docs/trl/en/kto_trainer)
that follows the same procedure.

Paired judgments can alternatively train a scalar reward. Under
`RewardModel.loss`, a reward $r$ scores the chosen response against the
rejected one as in the model of
[Bradley and Terry (1952)](https://doi.org/10.1093/biomet/39.3-4.324),

$$-\log\sigma\bigl(r(x,y^{+})-r(x,y^{-})\bigr),$$

and the loss is indifferent to whether the judgment came from a human
annotator or from a model serving as a
[judge](https://huggingface.co/docs/trl/en/reward_trainer).

## Sampling responses during training

When a reward depends on a response the model generates, we can sample
several responses to each prompt and evaluate them with the same reward
function. Consider a task whose reward is one when the continuation
contains *cat*. The behavior log probabilities in the rollout record the
probability each sampled token had when it was drawn, including the end
token when it occurred before the length limit.

```python
from qvr_lm.post_training import sample_group, group_criterion

policy.model.eval()
group = sample_group(policy, ["The animal was a"], samples=8, limit=12,
                     reward=lambda prompt, response: float("cat" in response.lower()))

def group_loss(model, rollout):
    return group_criterion(policy, rollout, reference=reference, kl_weight=0.02)

losses = optimize(policy.model, [group, group], group_loss, learning_rate=1e-5)
```

Here the reward measures an outcome of the whole response. Group
relative policy optimization (GRPO;
[Shao et al., 2024, eqs. 3–4 and §4.1.2](https://doi.org/10.48550/arXiv.2402.03300)) standardizes the
$k$ rewards of a prompt,

$$A_i=\frac{r_i-\bar r}{\mathrm{sd}(r)},$$

where $\mathrm{sd}$ is the population standard deviation. If all eight
responses earn the same reward, their advantages are zero. The reference
penalty may still contribute. For each sampled token with probability
ratio $u=\pi_{\mathrm{ref}}/\pi_\theta$, its contribution to the penalty
is $u-1-\log u$, which is nonnegative and vanishes only at $u=1$. The
penalty is averaged first over the tokens of a response and then over
responses.

With `method="rloo"`, the mean reward of the other responses to the
prompt provides a leave-one-out baseline for REINFORCE
([Williams, 1992](https://doi.org/10.1007/BF00992696)),

$$A_i=r_i-\frac{1}{k-1}\sum_{j\neq i}r_j.$$

The baseline for response $i$ does not depend on response $i$, so the
gradient estimate remains unbiased when a fresh group is drawn for each
update. [Ahmadian et al. (2024, §§2.2–2.3)](https://doi.org/10.18653/v1/2024.acl-long.662) include the
reference penalty in each response's reward before computing the
baseline. Here `kl_weight` adds the token-level penalty above to the
loss after the advantages have been computed.

A reward can also select the targets for a second round of supervised
training. `group.best_responses()` retains the highest-reward sampled
response for each prompt, including the sampled token IDs and the prompt
mask. In the event of a tie, the earliest sample enters the batch.
Passing this batch to `TokenTrainer.step` fits the selected responses by
maximum likelihood ([Ahmadian et al., 2024, §2.4 and app. C](https://doi.org/10.18653/v1/2024.acl-long.662)).
With two samples and unequal rewards, this update trains only on the
winner, while the leave-one-out estimator uses both samples, weighting
their log probability gradients by reward differences of opposite sign.

Proximal policy optimization (PPO; [Schulman et al., 2017](https://doi.org/10.48550/arXiv.1707.06347))
can instead estimate the expected return from each prefix. With
$\rho_t=\pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)$ and an
advantage estimate $\hat A_t$, its policy term maximizes

$$\min\bigl(\rho_t\hat A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\,\hat A_t\bigr).$$

The critic below reads the actor's hidden state before the sampled
token. The terminal reward occurs at the last sampled token, including
when the length limit ends a response. We hold the old values, returns,
and behavior probabilities fixed across the two updates.

```python
from qvr_lm.post_training import ActorCritic, ppo_targets, ppo_criterion

actor_critic = ActorCritic(policy).eval()
rollout = sample_group(policy, ["The animal was a"], samples=4, limit=12,
                       reward=lambda prompt, response: float("cat" in response.lower()))
targets = ppo_targets(actor_critic, rollout, reference=reference, kl_weight=0.02)
losses = optimize(actor_critic, [targets, targets], ppo_criterion, learning_rate=1e-5)
```

## Learning from a teacher

When the teacher provides a probability for every next token, the
student can fit that distribution even at positions where the two models
agree on the most probable token
([Hinton et al., 2015](https://doi.org/10.48550/arXiv.1503.02531)). The call
`distill(student, teacher, batch, temperature=2.0, hard_weight=0.2)`
assigns weight $0.2$ to the loss on the observed targets and $0.8$ to
the [temperature-scaled divergence](../objectives.qvr.md#fitting-a-scalar-criterion)
from the teacher's distribution, as in the
[PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
on the same loss. This criterion requires common token IDs.

A teacher that returns only text can generate targets for the student's
supervised trainer, which tokenizes them with the student's own
vocabulary. The decoding rule then determines which distribution the
student observes. For instance,
[Kim and Rush (2016, §§3.1–3.2)](https://doi.org/10.18653/v1/D16-1139) trained on the translation at
the top of the teacher's beam, an approximation to the mode of its
distribution over complete translations. Sampling from the teacher would
give different weights to the alternatives.

The [objectives module](../objectives.qvr.md) defines each of these
losses on scalar scores, and the [adaptation module](../adaptation.qvr.md)
exposes the updates to QVR programs.

## References

- Ahmadian, A., Cremer, C., Gallé, M., Fadaee, M., Kreutzer, J., Pietquin, O., Üstün, A., & Hooker, S. (2024). Back to basics: Revisiting REINFORCE-style optimization for learning from human feedback in LLMs. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 12248–12267. [doi:10.18653/v1/2024.acl-long.662](https://doi.org/10.18653/v1/2024.acl-long.662)
- Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324–345. [doi:10.1093/biomet/39.3-4.324](https://doi.org/10.1093/biomet/39.3-4.324)
- Ethayarajh, K., Xu, W., Muennighoff, N., Jurafsky, D., & Kiela, D. (2024). KTO: Model alignment as prospect theoretic optimization. In *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235. [doi:10.48550/arXiv.2402.01306](https://doi.org/10.48550/arXiv.2402.01306)
- Gheshlaghi Azar, M., Rowland, M., Piot, B., Guo, D., Calandriello, D., Valko, M., & Munos, R. (2024). A general theoretical paradigm to understand learning from human preferences. In *Proceedings of the 27th International Conference on Artificial Intelligence and Statistics*, PMLR 238. [doi:10.48550/arXiv.2310.12036](https://doi.org/10.48550/arXiv.2310.12036)
- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. arXiv preprint. [doi:10.48550/arXiv.1503.02531](https://doi.org/10.48550/arXiv.1503.02531)
- Kim, Y., & Rush, A. M. (2016). Sequence-level knowledge distillation. In *Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing*, 1317–1327. [doi:10.18653/v1/D16-1139](https://doi.org/10.18653/v1/D16-1139)
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. In *Advances in Neural Information Processing Systems 36*. [doi:10.48550/arXiv.2305.18290](https://doi.org/10.48550/arXiv.2305.18290)
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint. [doi:10.48550/arXiv.1707.06347](https://doi.org/10.48550/arXiv.1707.06347)
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint. [doi:10.48550/arXiv.2402.03300](https://doi.org/10.48550/arXiv.2402.03300)
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696)
