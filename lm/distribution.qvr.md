# Inference from a string probability

Suppose two token sequences decode to *cannot*. A model over token strings may assign different probabilities to the single token and the two-token sequence. If these are all the encodings of *cannot*, its probability under the decoder is the sum of the two token-string probabilities. The same calculation applies when the alternatives are paths in a [hidden-state model](structured.qvr.md).

A caller provides a function from complete outcomes of type `W` to log probabilities in nats. `D.None` represents zero mass. Passing the alternatives as a set counts a repeated encoding just once. To compute the sum without exponentiating a large negative number, we subtract the larger log probability before taking the exponential.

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

For independent observations we multiply their probabilities, so repeated observations contribute repeatedly to the corpus score. The empty corpus has probability one. The [worked example](examples/distribution.qvr.md) uses a finite lexicon as the sample space and conditions on a subset of its entries.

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

In Python, a scorer implements `log_mass(word)` and returns one scalar tensor.
A sampler implements `sample(generator=...)` and returns a complete string.
The outcome can be text or a tuple of token IDs. A scorer can sum over hidden
analyses internally. Its caller observes one probability for the resulting string.

The [training functions](../qvr_lm/distributions.py) fit any differentiable
`torch.nn.Module` with these methods. `fit_strings` needs only the score.
`fit_preferences` also takes a fixed reference scorer and pairs of complete
outcomes. `fit_rewards` draws fresh strings and weights their log probabilities by
their rewards relative to the other draws. To apply the latter two methods to
responses to a prompt, use a distribution conditional on that prompt. A causal
or encoder–decoder checkpoint exposes one through `checkpoint.as_distribution(context)`.

A whole-sentence exponential model assigns a log weight to a string using
features of the entire string. It has one partition function for the sample
space. [Rosenfeld (1997, §3)](https://www.cs.cmu.edu/~roni/papers/wsme-intro-IEEE-ASRU-9712.pdf)

`FiniteLanguageModel(words, scorer)` computes it exactly when the
support is finite and can be enumerated. On a larger space, the
[estimation module](estimation.qvr.md) works with an unnormalized log weight
or a joint model of a string and a latent analysis.

A teacher that can produce strings can train a student with
`distill_strings`. The student needs to score the observations in the
teacher's sample space. If two models tokenize text differently, the caller
must specify whether each outcome is a decoded text or an encoding.
For a sampler whose probabilities are unavailable, `estimate_event` counts
how many of a specified number of draws satisfy a predicate.
`fit_rankings` takes complete best-to-worst orderings and fits their
Plackett–Luce likelihood using the policy's log probability ratio to a
reference. A two-item ranking recovers the paired DPO objective.
[Rafailov et al. (2023, Appendix A.3)](https://arxiv.org/abs/2305.18290)

For a corpus containing several sources, `fit_conditionals` takes batches
of `ConditionalExample(context, word)` and a function `given(module, context)`
returning a scorer that shares the module's parameters. The corresponding
`fit_conditional_preferences` takes `ConditionalPreference(context, chosen,
rejected)`. It scores both responses under the same source and computes
the ratio to a fixed reference at that source. An encoder–decoder model
can thus fit a preference about two translations without assigning a
probability to the source sentence.
