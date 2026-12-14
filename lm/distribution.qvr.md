# Inference from a string probability

Suppose that two token sequences decode to *cannot*: a single token, and
*can* followed by *not*. A model over token strings may assign the two
sequences different probabilities, and neither is the probability of the
text. If these are all the encodings of *cannot*, the probability of the
text is their sum. The same calculation applies whenever an observable
event is a set of model outcomes, as when the outcomes are paths through a
[hidden-state model](structured.qvr.md) or strings of a finite lexicon.

This module provides the three operations that need nothing from a model
but a function $s:W\to\mathbb{R}\cup\{-\infty\}$ returning the log
probability of a complete outcome: (i) the probability of a finite event;
(ii) the conditional distribution given such an event; and (iii) the log
likelihood of a corpus. It then describes the Python estimators that fit
any differentiable scorer of this kind. Throughout, log probabilities are
in nats and `D.None` denotes $-\infty$, that is, probability zero.

## Events and conditioning

Let $p(w)=\exp s(w)$. For a finite set of outcomes $E\subseteq W$,

$$P(E)=\sum_{w\in E}p(w),\qquad p(w\mid E)=\frac{p(w)\,\mathbb{1}[w\in E]}{P(E)}.$$

We accumulate the sum in log space. For finite $a\geq b$,

$$\log(e^{a}+e^{b})=a+\log\bigl(1+e^{\,b-a}\bigr),$$

which never exponentiates a positive number, and $-\infty$ is the identity
of the operation. This is addition in the
[log semiring](https://en.wikipedia.org/wiki/Log_semiring), and
{qvr:ref}`log_add` implements it over `D.Option[Real]` from the
[standard data library](https://quivers.dev/reference/stdlib/data.qvr/).

The function {qvr:ref}`event` folds {qvr:ref}`log_add` over a `D.Set[W]`, so that a repeated
encoding is counted once. The function {qvr:ref}`conditional` returns an ordinary
probability, not a log probability: zero for an outcome outside the event
or with zero mass, and `D.None` when the event itself has probability
zero, since the conditional distribution is then undefined.

```qvr
import std.data as D

export define log_add(left : D.Option[Real], right : D.Option[Real]) : D.Option[Real] !{} =
    case (left, right)
        (D.None, _) =>
            return right
        (_, D.None) =>
            return left
        (D.Some(a), D.Some(b)) =>
            return D.Some(max(a,b) + log1p(exp(min(a,b) - max(a,b))))

export define event[W : Type](score : W -> D.Option[Real] !{| rho}, words : D.Set[W]) : D.Option[Real] !{| rho} =
    case words
        D.SetNil =>
            return D.None
        D.SetCons(word, rest) =>
            let first <- score(word)
            let later <- event[W](score, rest)
            log_add(first, later)

export define conditional[W : Type](score : W -> D.Option[Real] !{}, ord : W * W -> Int !{}, word : W, words : D.Set[W]) : D.Option[Real] !{} =
    let denominator <- event[W](score, words)
    case denominator
        D.None =>
            return D.None
        D.Some(total) =>
            let member <- D.set_member[W](ord, word, words)
            if member then
                let numerator <- score(word)
                case numerator
                    D.None =>
                        return D.Some(0.0)
                    D.Some(mass) =>
                        return D.Some(exp(mass - total))
            else
                return D.Some(0.0)
```

## The likelihood of a corpus

Independent observations multiply, so the log likelihood of a corpus
$\mathcal{C}=(w_1,\ldots,w_N)$ is

$$\log p(\mathcal{C})=\sum_{i=1}^{N}s(w_i).$$

A corpus is a list, not a set, and a repeated observation contributes
once per occurrence. The empty corpus has probability one, and a corpus
containing an impossible observation has probability zero. The
[worked example](examples/distribution.qvr.md) evaluates these operations
over a three-string lexicon.

```qvr
export define corpus[W : Type](score : W -> D.Option[Real] !{| rho}, words : D.List[W]) : D.Option[Real] !{| rho} =
    case words
        D.Nil =>
            return D.Some(0.0)
        D.Cons(word, rest) =>
            let first <- score(word)
            case first
                D.None =>
                    return D.None
                D.Some(a) =>
                    let later <- corpus[W](score, rest)
                    case later
                        D.None =>
                            return D.None
                        D.Some(b) =>
                            return D.Some(a + b)
```

## Fitting a user-defined distribution

In Python, a scorer is any object with a method `log_mass(word)` that
returns one scalar tensor, and a sampler is any object with a method
`sample(generator=...)` that returns a complete outcome. The outcome can
be a text or a tuple of token IDs. A scorer can sum over hidden analyses
internally, and its caller observes one probability for the resulting
string. The [training functions](../qvr_lm/distributions.py) fit any
`torch.nn.Module` with these methods, each by minimizing a criterion
through the [scalar trainer](objectives.qvr.md#fitting-a-scalar-criterion).

**Maximum likelihood.** `fit_strings` minimizes the mean negative log
probability of each batch of observed strings,
$-\tfrac{1}{N}\sum_i\log p_\theta(w_i)$, and needs only the score.

**Finite normalization.** A whole-sentence exponential model assigns a
log weight $f_\theta(w)$ to a string from features of the entire string,
with one partition function for the sample space
([Rosenfeld, 1997](https://doi.org/10.1109/ASRU.1997.659010)).
`FiniteLanguageModel(words, scorer)` computes that partition function
exactly over a declared finite support $S$:

$$p_\theta(w)=\frac{\exp f_\theta(w)}{\sum_{w'\in S}\exp f_\theta(w')}\quad\text{for } w\in S.$$

On a larger space, the [estimation module](estimation.qvr.md) works with
the unnormalized weight or with a joint model of a string and a latent
analysis.

**Preferences.** `fit_preferences` takes a fixed reference scorer and
pairs of a chosen and a rejected outcome, and applies the
[direct preference loss](objectives.qvr.md#two-responses-to-the-same-prompt)
to the four log probabilities. `fit_rankings` takes complete
best-to-worst orderings $w_1\succ\cdots\succ w_K$ and fits their
[Plackett–Luce](https://en.wikipedia.org/wiki/Discrete_choice#exploded-logit)
likelihood ([Plackett, 1975](https://doi.org/10.2307/2346567)) with the scaled log ratio
$r_i=\beta\,(\log p_\theta(w_i)-\log p_{\mathrm{ref}}(w_i))$ as the worth
of each item:

$$\mathcal{L}=-\sum_{i=1}^{K-1}\Bigl(r_i-\log\sum_{j=i}^{K}e^{r_j}\Bigr).$$

A two-item ranking recovers the paired objective of
[Rafailov et al. (2023)](https://doi.org/10.48550/arXiv.2305.18290).

**Rewards.** `fit_rewards` draws $K\geq 2$ fresh strings from the model at
each update, scores them with a caller-supplied reward $R$, and minimizes
$-\tfrac{1}{K}\sum_i A_i\log p_\theta(w_i)$, where the advantage

$$A_i=R(w_i)-\frac{1}{K-1}\sum_{j\neq i}R(w_j)$$

subtracts the mean reward of the other draws. Since that baseline does not
depend on $w_i$, the gradient remains an unbiased estimate of the gradient
of the expected reward ([Williams, 1992](https://doi.org/10.1007/BF00992696)).

**Conditional distributions.** To apply these estimators to responses to
a prompt, use a distribution conditional on that prompt. A causal or
encoder–decoder [checkpoint](checkpoint.qvr.md) exposes one through
`checkpoint.as_distribution(context)`. For a corpus with several sources,
`fit_conditionals` takes batches of `ConditionalExample(context, word)`
and a function `given(module, context)` that returns a scorer sharing the
module's parameters, and `fit_conditional_preferences` takes
`ConditionalPreference(context, chosen, rejected)`. Both responses are
scored under the same source, so an encoder–decoder model can fit a
preference between two translations without assigning a probability to
the source sentence.

**Sampling-only models.** A teacher that can produce strings can train a
student with `distill_strings`, which fits the student by maximum
likelihood to fresh draws from the teacher. The student must be able to
score outcomes in the teacher's sample space, and if the two models
tokenize text differently, the caller must decide whether an outcome is a
decoded text or an encoding. For a sampler whose probabilities are
unavailable, `estimate_event` returns the number of draws, out of a
specified number, that satisfy a predicate.

These operations take the string probability as given. The
[autoregressive module](autoregressive.qvr.md) constructs one from a
next-symbol distribution, the [string models](strings.qvr.md) and
[structured models](structured.qvr.md) construct one by marginalizing a
latent variable, and the [runtime module](runtime.qvr.md) lets a QVR
program call a scorer that is implemented in Python.

## References

- Plackett, R. L. (1975). The analysis of permutations. *Applied Statistics*, 24(2), 193–202. [doi:10.2307/2346567](https://doi.org/10.2307/2346567)
- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). Direct preference optimization: Your language model is secretly a reward model. In *Advances in Neural Information Processing Systems 36*. [doi:10.48550/arXiv.2305.18290](https://doi.org/10.48550/arXiv.2305.18290)
- Rosenfeld, R. (1997). A whole sentence maximum entropy language model. In *1997 IEEE Workshop on Automatic Speech Recognition and Understanding Proceedings*, 230–237. [doi:10.1109/ASRU.1997.659010](https://doi.org/10.1109/ASRU.1997.659010)
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256. [doi:10.1007/BF00992696](https://doi.org/10.1007/BF00992696)
