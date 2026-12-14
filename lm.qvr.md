# Language models in QVR

A *language model* over an alphabet $\Sigma$ is a probability distribution
on the finite strings $\Sigma^*$, the empty string $\varepsilon$ included.
Writing $p(w)$ for the probability of $w$, we thus require

$$p(w)\geq 0\quad\text{and}\quad\sum_{w\in\Sigma^*}p(w)=1.$$

Two models can agree on this distribution while disagreeing about how a
string is generated, and the generative story determines which questions
are cheap to answer. A model that draws one symbol at a time can score the
next word after *the child*. A model that derives *they can fish* from a
tree can report how much of the string's probability each bracketing
contributes. And a model that predicts a masked word from both of its
sides does not, without further assumptions, assign a probability to a
string at all.

This package provides (i) the model families, each with the exact
computation of its string probability; (ii) the estimators that fit them,
or a pretrained checkpoint, to observations, preferences, and rewards; and
(iii) the quantities by which fitted models are compared. This module
states the definitions the others share and defines the corpus-level
score. We first distinguish the ways a model can be normalized, then
survey the families, the training signals, and the token score.

## Normalization and the chain rule

Most of the models here are *autoregressive*: they define a next-symbol
distribution $p(\cdot\mid w_{<t})$ over $\Sigma\cup\{\mathrm{EOS}\}$ after
every prefix, where $\mathrm{EOS}$ is the decision to stop. By the
[chain rule](https://en.wikipedia.org/wiki/Chain_rule_(probability)), a
string $w=w_1\cdots w_n$ then has probability

$$p(w)=p(\mathrm{EOS}\mid w)\prod_{t=1}^{n}p(w_t\mid w_{<t}).$$

Local normalization does not by itself guarantee a language model. The
mass $\sum_{w\in\Sigma^*}p(w)$ is the probability that generation
eventually stops, and it can fall below one when the stop probability
decays quickly enough along some continuation. A model is *tight* when
this mass is exactly one ([Booth and Thompson, 1973](https://doi.org/10.1109/T-C.1973.223746);
[Du et al., 2023](https://doi.org/10.18653/v1/2023.acl-long.543)). Each family in this package states the
condition under which it is tight: a positive smoothing constant for the
[n-gram models](lm/ngram.qvr.md), bounded logits for the
[recurrent model](lm/recurrent.qvr.md), a branching bound for the
[probabilistic grammar](lm/structured.qvr.md), and a finite maximum length
for [mask diffusion](lm/diffusion.qvr.md).

The chain rule also separates two events that are easy to conflate. The
*prefix probability* of $w$ is the probability of every string that begins
with $w$, that is, the product above without its stop factor. The *string
probability* includes it. The [autoregressive
module](lm/autoregressive.qvr.md) computes both from a single scoring
function, and the [surprisal module](lm/surprisal.qvr.md) reports the
factors one at a time.

## The model families

The families differ in what is latent. In a [latent-class string
model](lm/strings.qvr.md), one class is drawn for the whole string and
the symbols are conditionally independent given it. In an
[n-gram model](lm/ngram.qvr.md) nothing is latent, and each symbol depends
on a bounded history. A [recurrent model](lm/recurrent.qvr.md) replaces
the bounded history with a learned state. A
[hidden Markov model or probabilistic context-free
grammar](lm/structured.qvr.md) sums over state paths or parse trees, and
[mask diffusion](lm/diffusion.qvr.md) sums over the orders in which
positions are revealed. A whole-string scorer assigns an unnormalized
weight to each string and is normalized either
[exactly over a finite support](lm/distribution.qvr.md) or
[by estimation](lm/estimation.qvr.md).

The [checkpoint interface](lm/checkpoint.qvr.md) exposes pretrained
networks under three queries. A causal checkpoint scores a continuation
given its left context. An encoder–decoder checkpoint scores an output
given a source, and so defines one conditional language model per source.
A masked-token predictor scores a replacement given the context on both
sides of a gap. Masked-token training leaves the distribution of string
lengths unspecified and does not require the conditionals at a given
length to agree with a single joint distribution
([Torroba Hennigen and Kim, 2023](https://doi.org/10.18653/v1/2023.acl-short.99)), so the package keeps
these scores separate from string probabilities.

To add a model in QVR, pass its complete-string scoring function to
[`lm.distribution.event`](lm/distribution.qvr.md) or its next-symbol
function to [`lm.autoregressive.log_mass`](lm/autoregressive.qvr.md). In
Python, `fit_strings` and `fit_preferences` accept any module whose
`log_mass` returns a differentiable scalar, and a
[runtime factory](lm/runtime.qvr.md) makes that module available to QVR
programs, as in the [lexicon experiment](lm/examples/runtime.qvr.md).

## Training signals

The observations determine the estimator. From a corpus, we can
[count histories](lm/examples/counts.qvr.md), fit the recurrent model, or
train a checkpoint by [next-token, masked-token, or span
reconstruction](lm/examples/pretraining.qvr.md), with the
[categorical observation](lm/likelihood.qvr.md) scoring the selected
positions. The [corpus example](lm/examples/corpus.qvr.md) carries this
through from sharded documents to a resumable fit. From
[preference pairs, binary judgments, sampled rewards, or a teacher's
predictions](lm/examples/feedback.qvr.md), the
[objectives module](lm/objectives.qvr.md) defines the corresponding
losses. And an existing checkpoint can be
[updated in place](lm/adaptation.qvr.md) and
[queried before and after](lm/examples/query.qvr.md).

## Aggregating token scores

Suppose that we want to compare *slept* with *fell asleep* after *the
child*. Each continuation may occupy several token positions, and by the
chain rule its log probability is the sum of the log probabilities of
those tokens, each conditioned on the tokens before it. A `Score` thus
carries a summed log probability in nats and the number of tokens that
entered the sum, and two scores combine by adding both fields.

```qvr
import std.data as D

export record Score {log_probability : Real, tokens : Int}

export define total(a : Score, b : Score) : Score !{} =
    return {log_probability = a.log_probability + b.log_probability, tokens = a.tokens + b.tokens}

export define observation(log_probability : Real) : Score !{} =
    return {log_probability = log_probability, tokens = 1}
```

For a corpus $\mathcal{C}$ whose scored tokens number
$N=\sum_{w\in\mathcal{C}}N_w$, the
[*cross entropy*](https://en.wikipedia.org/wiki/Cross-entropy) of the
model is the mean negative log probability per token, and the
[*perplexity*](https://en.wikipedia.org/wiki/Perplexity) is its
exponential:

$$H(\mathcal{C})=-\frac{1}{N}\sum_{w\in\mathcal{C}}\log p(w),\qquad \mathrm{PPL}(\mathcal{C})=\exp H(\mathcal{C}).$$

With the natural logarithm, $H$ is in nats per token, and $H/\log 2$ is in
bits. Summing both fields before dividing gives each scored token equal
weight. Averaging per-sentence means instead would weight a token of a
short sentence more heavily than a token of a long one.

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

A sequence with no scored positions contributes zero to both totals. We
can include it when combining batches, though its own mean is undefined,
and {qvr:ref}`cross_entropy` returns `D.None` for it.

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

A potential worry about these quantities is that they depend on the
tokenization as much as on the model. While two models with a common
tokenizer and the same convention for sentence boundaries can be compared
directly, a model with a finer vocabulary spreads the same string over
more tokens and so reports a lower per-token cross entropy for the same
string probability. If a corpus of $C$ characters is scored as $N$ tokens,
the cross entropy in bits per character is $N\,H/(C\log 2)$, a unit that
any two tokenizations of the same text share. The
[evaluation module](lm/evaluation.qvr.md) accordingly refuses to form a
per-token ratio when two scores count different numbers of tokens.

The [evaluation module](lm/evaluation.qvr.md) builds held-out comparisons
and benchmark reports on these scores, the
[surprisal module](lm/surprisal.qvr.md) decomposes them by position, and
the [collected references](REFERENCES.md) list the sources for every
module.

## References

- Booth, T. L., & Thompson, R. A. (1973). Applying probability measures to abstract languages. *IEEE Transactions on Computers*, C-22(5), 442–450. [doi:10.1109/T-C.1973.223746](https://doi.org/10.1109/T-C.1973.223746)
- Du, L., Torroba Hennigen, L., Pimentel, T., Meister, C., Eisner, J., & Cotterell, R. (2023). A measure-theoretic characterization of tight language models. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 9744–9770. [doi:10.18653/v1/2023.acl-long.543](https://doi.org/10.18653/v1/2023.acl-long.543)
- Torroba Hennigen, L., & Kim, Y. (2023). Deriving language models from masked language models. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, 1149–1159. [doi:10.18653/v1/2023.acl-short.99](https://doi.org/10.18653/v1/2023.acl-short.99)
