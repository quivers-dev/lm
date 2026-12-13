# Language models in QVR

A language model over an alphabet $\Sigma$ is a probability distribution on
the finite strings $\Sigma^*$, including the empty string. Thus if $p(w)$
is the probability the model assigns to $w$, we require
$\sum_{w\in\Sigma^*} p(w)=1$. Two models might agree on that distribution
while making different choices about how to generate a string.

In [a length model](lm/strings.qvr.md), we first draw a length and a latent
class, then draw the symbols at that length from the distribution associated
with the class. In [an n-gram model](lm/ngram.qvr.md), we draw one symbol at
a time, conditioning each draw on a bounded history. An autoregressive
model of this kind defines a distribution on finite strings when it stops
with probability one. The probability of *the child slept* thus includes
the probability of stopping after *slept*. A [recurrent model](lm/recurrent.qvr.md)
can condition the next draw on a learned representation of the entire prefix.

The [checkpoint interface](lm/checkpoint.qvr.md) distinguishes three
queries. A causal checkpoint scores a continuation given its left context.
An encoder–decoder checkpoint scores an output given a source string,
defining a conditional distribution for each source at which the decoder
terminates with probability one.
A masked-token predictor scores a replacement given the visible context on
both sides of a gap. Masked-token training leaves the distribution of string lengths unspecified
and places no requirement that the conditionals at a given length agree
with a single joint distribution. The package makes them available for cloze
experiments and masked-token training through a separate score.

## Which distinctions change what we compute?

If two derivations yield the same sentence, both contribute to its
probability. A [hidden Markov model](lm/structured.qvr.md) sums over state
paths using the forward algorithm. A probabilistic context-free grammar
uses the inside algorithm to sum over trees. These models can be compared
on observable sentences even when their latent analyses have different
types. The [worked examples](lm/examples/structured.qvr.md) include a
string with two distinct bracketings.

Other models assign a weight directly to the complete string. Given a
finite lexicon, a [whole-string scorer](lm/distribution.qvr.md) can
normalize by summing these weights. If only a sample or an unnormalized
joint score is available, the [estimation module](lm/estimation.qvr.md)
describes which additional observations or proposals are needed for
training. In [mask diffusion](lm/diffusion.qvr.md), for instance, the
unobserved choices include the steps at which words first become visible.
Sampling a reveal history is cheaper than summing all the histories of a
long string.

To add a model in QVR, pass its complete-string scoring function to
`lm.distribution.event` or its next-symbol function to
[`lm.autoregressive.log_mass`](lm/autoregressive.qvr.md). In Python,
`fit_strings` and `fit_preferences` accept a module whose `log_mass`
returns a differentiable scalar. A model that can also sample can receive
rewards on its own strings. A [runtime factory](lm/runtime.qvr.md) makes
the same model available to QVR consumers, as in the [lexicon
experiment](lm/examples/runtime.qvr.md). The [research references](REFERENCES.md)
identify the constructions and training objectives used in these modules.

## Training and using a model

To estimate a model from a corpus, we can [count strings and their
histories](lm/examples/counts.qvr.md), fit the recurrent model, or
initialize a checkpoint from its architecture and tokenizer. The
[pretraining examples](lm/examples/pretraining.qvr.md) specify which
positions enter the loss for a raw sentence, an instruction and response,
or a pair of strings. The [categorical observation](lm/likelihood.qvr.md)
scores those selected positions under a common Quivers program.

The [corpus example](lm/examples/corpus.qvr.md) assigns documents to splits,
trains a tokenizer, and resumes fitting a causal model after a completed
batch. Use [held-out likelihood or a benchmark](lm/evaluation.qvr.md) to
compare models trained on those data. The [n-gram module](lm/ngram.qvr.md)
also describes the Python estimator and its ARPA interface.

When weights are already available, the [checkpoint example](lm/examples/query.qvr.md)
loads them through a runtime provider and the [adaptation module](lm/adaptation.qvr.md)
measures a prediction before and after an update. The [feedback examples](lm/examples/feedback.qvr.md)
fit a policy with a [preference objective](lm/objectives.qvr.md), update it from
rewards on its own samples, and fit a student to predictions from a teacher.

## Aggregating token scores

Suppose that we want to compare *slept* after *the child* with *fell asleep*
in the same context. Each continuation may occupy several token positions.
To recover its log probability, we sum the log probabilities assigned to
those tokens, conditioning each prediction on the preceding tokens.

```qvr
import std.data as D

export record Score {log_probability : Real, tokens : Int}

export define total(a : Score, b : Score) : Score !{} =
    return {log_probability = a.log_probability + b.log_probability, tokens = a.tokens + b.tokens}

export define observation(log_probability : Real) : Score !{} =
    return {log_probability = log_probability, tokens = 1}
```

For a corpus with sentences of different lengths, summing both fields before
dividing gives each scored token equal weight. The exponential of the mean
negative log probability in nats is the token perplexity. This comparison
requires a common tokenization and the same convention for sentence boundaries.

```qvr
export define cross_entropy(s : Score) : D.Option[Real] !{} =
    if s.tokens > 0 then
        return D.Some((0.0 - s.log_probability) / real(s.tokens))
    else
        return D.None

export define perplexity(s : Score) : D.Option[Real] !{} =
    let entropy <- cross_entropy(s)
    case entropy
        D.Some(h) =>
            return D.Some(exp(h))
        D.None =>
            return D.None
```

A sequence with no scored positions contributes zero to both totals.
We can include it when combining batches, though its own mean loss is
undefined.

```qvr
define corpus_entropy() : D.Option[Real] !{} =
    let a <- observation(-1.0)
    let both <- total(a, {log_probability = -5.0, tokens = 2})
    cross_entropy(both)

define empty_entropy() : D.Option[Real] !{} =
    cross_entropy({log_probability = 0.0, tokens = 0})

define certain_perplexity() : D.Option[Real] !{} =
    let certain <- observation(0.0)
    perplexity(certain)
```

```qvr example [numbers=float64]
expect corpus_entropy() == D.Some(2.0)
expect empty_entropy() == D.None
expect certain_perplexity() == D.Some(1.0)
```
