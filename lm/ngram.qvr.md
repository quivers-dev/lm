# How much of the preceding sentence does a count model retain?

Suppose that *the dog sleeps* and *the child sleeps* are equally frequent.
A bigram model can distinguish the two histories when it predicts
*sleeps*, but once it has seen *sleeps*, both sentences have the same
distribution over continuations. An *n-gram model* of order $n$ makes
this equivalence its defining assumption: the next token depends on the
prefix only through its final $n-1$ tokens,

$$p(w_t\mid w_{<t})=p(w_t\mid w_{t-n+1}\cdots w_{t-1}).$$

The conditional distributions can then be estimated from counts, and the
estimation problem becomes one of *smoothing*: deciding how much
probability an estimator should reserve for continuations it has not
observed after a history, and how to divide it among them.

This module provides three estimators that answer the smoothing question
differently: (i) additive smoothing, which reserves the same mass for
every unseen continuation; (ii) one-count smoothing, which interpolates
with shorter histories in proportion to how many continuations were seen
exactly once; and (iii) in Python, interpolated modified Kneser–Ney
smoothing, read and written in the ARPA format. We define the counts, then
each estimator, and then the condition under which all three are tight.
The [counts example](examples/counts.qvr.md) evaluates the first two by
hand on a two-sentence corpus.

## Counting predictions

We count the end of each sentence as one prediction, including when the
sentence is empty. For a vocabulary of size $V$, the ordinary tokens have
IDs $0,\ldots,V-1$ and the end of the sentence has ID $V$, so every
history has $V+1$ possible continuations. A sentence of $n$ tokens thus
contributes $n+1$ predictions, and a token outside the vocabulary makes
the whole corpus invalid.

For a history $h$ and a continuation $w$, let $c(h,w)$ be the number of
predictions of $w$ after $h$ and let $c(h)=\sum_w c(h,w)$ be the number of
predictions after $h$. A `Counts` record stores both tables as
[finite maps](https://quivers.dev/reference/stdlib/data.qvr/). Each
history is stored in reverse order, so that appending the latest token
places it at the head of the list and truncation to $n-1$ tokens is a
`take`. The public scoring functions accept sentences and prefixes in
reading order. At the start of a sentence the history is empty, and it
grows until it reaches $n-1$ tokens.

```qvr
import std.data as D

export record Counts {contexts : D.FiniteMap[D.List[Int], Int], events : D.FiniteMap[D.List[Int], Int]}
export record Model {order : Int, vocabulary : Int, alpha : Real, counts : Counts}

define compare_keys(left : D.List[Int], right : D.List[Int]) : Int !{} =
    let order <- D.List.ord[Int](D.ord_int, left, right)
    return order

define increment(counts : Counts, history : D.List[Int], token : Int) : Counts !{} =
    let contexts <- D.map_insert_with[D.List[Int], Int](compare_keys, D.add_int, history, 1, counts.contexts)
    let events <- D.map_insert_with[D.List[Int], Int](compare_keys, D.add_int, D.Cons(token, history), 1, counts.events)
    return {contexts = contexts, events = events}

define advance(order : Int, history : D.List[Int], token : Int) : D.List[Int] !{} =
    D.take[Int](order - 1, D.Cons(token, history))

define add_sentence(order : Int, vocabulary : Int, counts : Counts, history : D.List[Int], tokens : D.List[Int]) : D.Option[Counts] !{} =
    case tokens
        D.Nil =>
            let result <- increment(counts, history, vocabulary)
            return D.Some(result)
        D.Cons(token, tail) =>
            if token < 0 || token >= vocabulary then
                return D.None
            else
                let updated <- increment(counts, history, token)
                let context <- advance(order, history, token)
                add_sentence(order, vocabulary, updated, context, tail)
```

Counts are additive over corpora. Given a second corpus encoded with the
same vocabulary, {qvr:ref}`update` adds its counts to those already in the
model, and so a corpus may be divided into batches at sentence boundaries
without changing the estimate. {qvr:ref}`fit` starts from empty tables and
requires an order of at least one, a nonempty vocabulary, and a finite
positive smoothing constant.

```qvr
define accumulate(order : Int, vocabulary : Int, counts : Counts, sentences : D.List[D.List[Int]]) : D.Option[Counts] !{} =
    case sentences
        D.Nil =>
            return D.Some(counts)
        D.Cons(sentence, more) =>
            let after <- add_sentence(order, vocabulary, counts, D.Nil, sentence)
            case after
                D.None =>
                    return D.None
                D.Some(updated) =>
                    accumulate(order, vocabulary, updated, more)

export define update(model : Model, sentences : D.List[D.List[Int]]) : D.Option[Model] !{} =
    let fitted <- accumulate(model.order, model.vocabulary, model.counts, sentences)
    case fitted
        D.None =>
            return D.None
        D.Some(counts) =>
            return D.Some({order = model.order, vocabulary = model.vocabulary, alpha = model.alpha, counts = counts})

export define fit(order : Int, vocabulary : Int, alpha : Real, sentences : D.List[D.List[Int]]) : D.Option[Model] !{} =
    let valid <- positive_finite(alpha)
    if order >= 1 && vocabulary >= 1 && valid then
        let start = {contexts = (D.MapNil : D.FiniteMap[D.List[Int], Int]), events = (D.MapNil : D.FiniteMap[D.List[Int], Int])}
        let model = {order = order, vocabulary = vocabulary, alpha = alpha, counts = start}
        update(model, sentences)
    else
        return D.None

define positive_finite(value : Real) : Bool !{} =
    return value > 0.0 && (value - value) == 0.0
```

## Additive smoothing

[Additive smoothing](https://en.wikipedia.org/wiki/Additive_smoothing)
assigns each possible continuation a pseudocount $\alpha>0$:

$$p_\alpha(w\mid h)=\frac{c(h,w)+\alpha}{c(h)+(V+1)\alpha}.$$

A history absent from training gives each continuation probability
$1/(V+1)$. Two tokens absent after a given history also receive the same
probability there, even if one occurs much more often elsewhere in the
corpus, which is the limitation the interpolated estimators address
([Chen and Goodman, 1996](https://doi.org/10.3115/981863.981904)). For $\alpha>1$ the implementation
divides the numerator and the denominator by $\alpha$, which leaves the
ratio unchanged and keeps a very large pseudocount from overflowing.

To include unknown words in this distribution, reserve an ordinary token
ID for them when encoding the corpus. The model can then learn which
histories tend to precede a word outside the vocabulary.

```qvr
define conditional(model : Model, history : D.List[Int], token : Int) : Real !{} =
    let total <- D.map_get_or[D.List[Int], Int](compare_keys, history, 0, model.counts.contexts)
    let observed <- D.map_get_or[D.List[Int], Int](compare_keys, D.Cons(token, history), 0, model.counts.events)
    if model.alpha > 1.0 then
        return (real(observed) / model.alpha + 1.0) / (real(total) / model.alpha + real(model.vocabulary + 1))
    else
        return (real(observed) + model.alpha) / (real(total) + real(model.vocabulary + 1) * model.alpha)

define prefix_history(order : Int, vocabulary : Int, history : D.List[Int], tokens : D.List[Int]) : D.Option[D.List[Int]] !{} =
    case tokens
        D.Nil =>
            return D.Some(history)
        D.Cons(token, tail) =>
            if token < 0 || token >= vocabulary then
                return D.None
            else
                let next <- advance(order, history, token)
                prefix_history(order, vocabulary, next, tail)

export define probability(model : Model, prefix : D.List[Int], token : Int) : D.Option[Real] !{} =
    if token < 0 || token > model.vocabulary then
        return D.None
    else
        let checked <- prefix_history(model.order, model.vocabulary, D.Nil, prefix)
        case checked
            D.None =>
                return D.None
            D.Some(history) =>
                let p <- conditional(model, history, token)
                return D.Some(p)
```

The log probability of a complete sentence is the sum of its $n+1$ log
conditionals, the last of which is the prediction of the end:

$$\log p(w)=\sum_{t=1}^{n}\log p_\alpha(w_t\mid h_t)+\log p_\alpha(V\mid h_{n+1}),$$

where $h_t$ is the truncated history before position $t$. Summing logs
also lets us score a sentence whose probability would underflow as a
product.

```qvr
export define log_probability(model : Model, sentence : D.List[Int]) : D.Option[Real] !{} =
    score_from(D.Nil, sentence, 0.0)
where
    define score_from(history : D.List[Int], tokens : D.List[Int], total : Real) : D.Option[Real] !{} =
        case tokens
            D.Nil =>
                let stop <- conditional(model, history, model.vocabulary)
                return D.Some(total + log(stop))
            D.Cons(token, tail) =>
                if token < 0 || token >= model.vocabulary then
                    return D.None
                else
                    let p <- conditional(model, history, token)
                    let next <- advance(model.order, history, token)
                    score_from(next, tail, total + log(p))
```

## Interpolating successively shorter histories

Suppose that a history occurs ten times. If all ten continuations differ,
the observed frequencies give us less reason to expect another occurrence
of a particular continuation than if all ten are the same. In *one-count
smoothing*, the number of continuation types seen exactly once after $h$,

$$n_1(h)=\bigl|\{w : c(h,w)=1\}\bigr|,$$

determines how strongly to weight the distribution of the next shorter
history $h'$, which drops the oldest token of $h$
([Chen and Goodman, 1996](https://doi.org/10.3115/981863.981904)). With parameters $\beta,\gamma>0$ and
$a_h=\gamma\,(n_1(h)+\beta)$,

$$p_1(w\mid h)=\frac{c(h,w)+a_h\,p_1(w\mid h')}{c(h)+a_h}.$$

The recursion ends at the empty history, whose lower-order distribution
is uniform over the $V+1$ continuations. A history with $c(h)=0$ inherits
the estimate of $h'$ unchanged. Each level is a convex combination of the
relative frequency $c(h,w)/c(h)$ and the lower-order estimate with weight
$a_h/(c(h)+a_h)$ on the latter, so $p_1(\cdot\mid h)$ is a distribution
whenever $p_1(\cdot\mid h')$ is.

Unlike the additive model, this estimator counts every suffix of a
history, padding the start of a sentence with $n-1$ boundary markers with
ID $-1$. Only ordinary tokens and the end can be predicted. The two
smoothing parameters are shared across orders. To choose their values on
held-out sentences, compare the summed log probabilities returned by
{qvr:ref}`one_count_log_probability`.

```qvr
export record OneCount {order : Int, vocabulary : Int, beta : Real, gamma : Real, counts : Counts, singletons : D.FiniteMap[D.List[Int], Int]}

define add_suffixes(model : OneCount, history : D.List[Int], token : Int) : OneCount !{} =
    let previous <- D.map_get_or[D.List[Int], Int](compare_keys, D.Cons(token, history), 0, model.counts.events)
    let counts <- increment(model.counts, history, token)
    let singletons <- adjust_singletons(previous)
    let updated = {order = model.order, vocabulary = model.vocabulary, beta = model.beta, gamma = model.gamma, counts = counts, singletons = singletons}
    case history
        D.Nil =>
            return updated
        D.Cons(_, shorter) =>
            add_suffixes(updated, shorter, token)
where
    define adjust_singletons(previous : Int) : D.FiniteMap[D.List[Int], Int] !{} =
        if previous == 0 then
            D.map_insert_with[D.List[Int], Int](compare_keys, D.add_int, history, 1, model.singletons)
        else
            if previous == 1 then
                D.map_insert_with[D.List[Int], Int](compare_keys, D.add_int, history, -1, model.singletons)
            else
                return model.singletons

define add_one_count_sentence(model : OneCount, reverse_history : D.List[Int], tokens : D.List[Int]) : D.Option[OneCount] !{} =
    let history <- D.reverse[Int](reverse_history)
    case tokens
        D.Nil =>
            let updated <- add_suffixes(model, history, model.vocabulary)
            return D.Some(updated)
        D.Cons(token, tail) =>
            if token < 0 || token >= model.vocabulary then
                return D.None
            else
                let updated <- add_suffixes(model, history, token)
                let next <- advance(model.order, reverse_history, token)
                add_one_count_sentence(updated, next, tail)

export define update_one_count(model : OneCount, sentences : D.List[D.List[Int]]) : D.Option[OneCount] !{} =
    case sentences
        D.Nil =>
            return D.Some(model)
        D.Cons(sentence, rest) =>
            let start <- D.replicate[Int](model.order - 1, -1)
            let after <- add_one_count_sentence(model, start, sentence)
            case after
                D.None =>
                    return D.None
                D.Some(updated) =>
                    update_one_count(updated, rest)

export define fit_one_count(order : Int, vocabulary : Int, beta : Real, gamma : Real, sentences : D.List[D.List[Int]]) : D.Option[OneCount] !{} =
    let valid_beta <- positive_finite(beta)
    let valid_gamma <- positive_finite(gamma)
    if order >= 1 && vocabulary >= 1 && valid_beta && valid_gamma then
        let empty = (D.MapNil : D.FiniteMap[D.List[Int], Int])
        let counts = {contexts = empty, events = empty}
        update_one_count({order = order, vocabulary = vocabulary, beta = beta, gamma = gamma, counts = counts, singletons = empty}, sentences)
    else
        return D.None
```

The singleton counts are maintained online. The first observation of
$(h,w)$ increases $n_1(h)$ by one and the second decreases it by one,
while later observations change only $c(h,w)$. A query thus visits only
the suffixes of its own history, in time linear in the order.

```qvr
define one_count_estimate(model : OneCount, history : D.List[Int], token : Int) : Real !{} =
    let lower <- shorter_probability(history)
    let total <- D.map_get_or[D.List[Int], Int](compare_keys, history, 0, model.counts.contexts)
    if total == 0 then
        return lower
    else
        let observed <- D.map_get_or[D.List[Int], Int](compare_keys, D.Cons(token, history), 0, model.counts.events)
        let singletons <- D.map_get_or[D.List[Int], Int](compare_keys, history, 0, model.singletons)
        let ratio = (real(total) / (real(singletons) + model.beta)) / model.gamma
        let empirical = real(observed) / real(total)
        if ratio >= 1.0 then
            let inverse = 1.0 / ratio
            return (empirical + inverse * lower) / (1.0 + inverse)
        else
            return (ratio * empirical + lower) / (ratio + 1.0)
where
    define shorter_probability(context : D.List[Int]) : Real !{} =
        case context
            D.Nil =>
                return 1.0 / real(model.vocabulary + 1)
            D.Cons(_, shorter) =>
                one_count_estimate(model, shorter, token)

export define one_count_probability(model : OneCount, prefix : D.List[Int], token : Int) : D.Option[Real] !{} =
    if token < 0 || token > model.vocabulary then
        return D.None
    else
        let start <- D.replicate[Int](model.order - 1, -1)
        let checked <- prefix_history(model.order, model.vocabulary, start, prefix)
        case checked
            D.None =>
                return D.None
            D.Some(reverse_history) =>
                let history <- D.reverse[Int](reverse_history)
                let p <- one_count_estimate(model, history, token)
                return D.Some(p)

export define one_count_log_probability(model : OneCount, sentence : D.List[Int]) : D.Option[Real] !{} =
    let start <- D.replicate[Int](model.order - 1, -1)
    score_from(start, sentence, 0.0)
where
    define score_from(reverse_history : D.List[Int], tokens : D.List[Int], total : Real) : D.Option[Real] !{} =
        let history <- D.reverse[Int](reverse_history)
        case tokens
            D.Nil =>
                let stop <- one_count_estimate(model, history, model.vocabulary)
                return D.Some(total + log(stop))
            D.Cons(token, tail) =>
                if token < 0 || token >= model.vocabulary then
                    return D.None
                else
                    let p <- one_count_estimate(model, history, token)
                    let next <- advance(model.order, reverse_history, token)
                    score_from(next, tail, total + log(p))
```

## Tightness

For either estimator, every history assigns positive probability to the
end of the sentence. A finite vocabulary and a fixed order admit only
finitely many histories, so these probabilities have a positive minimum
$\epsilon$, and the probability of continuing for $m$ more tokens is at
most $(1-\epsilon)^m$. Both estimators thus define language models, a
special case of the finite-state criterion for tightness
([Du et al., 2023, Theorem 5.3](https://doi.org/10.18653/v1/2023.acl-long.543)).

## Modified Kneser–Ney and ARPA files

When the context *the child* has not been seen before *slept*, an
estimator can ask how widely *slept* occurs across left contexts instead
of how often it occurs. In
[Kneser–Ney smoothing](https://en.wikipedia.org/wiki/Kneser%E2%80%93Ney_smoothing),
the lower orders replace the raw count of an n-gram $g$ with its
*continuation count* $N_{1+}(\bullet\,g)$, the number of distinct tokens
that precede $g$. Raw counts are kept at the highest order and for
n-grams that begin at the sentence boundary, which have no left context
([Heafield et al., 2013](https://aclanthology.org/P13-2121/)).

The *modified* variant uses three discounts per order, for counts of one,
two, and at least three ([Chen and Goodman, 1999](https://doi.org/10.1006/csla.1999.0128)). With
$n_k$ the number of n-grams of that order whose adjusted count is $k$ and
$Y=n_1/(n_1+2n_2)$,

$$D_1=1-2Y\frac{n_2}{n_1},\qquad D_2=2-3Y\frac{n_3}{n_2},\qquad D_{3+}=3-4Y\frac{n_4}{n_3}.$$

Writing $c$ for the adjusted counts, $D(c)$ for the discount that applies
to a count, and $c(h\,\bullet)=\sum_w c(hw)$, the interpolated estimate is

$$p_{\mathrm{KN}}(w\mid h)=\frac{c(hw)-D(c(hw))}{c(h\,\bullet)}+\gamma(h)\,p_{\mathrm{KN}}(w\mid h'),\qquad \gamma(h)=\frac{\sum_{w}D(c(hw))}{c(h\,\bullet)},$$

so that the mass removed by discounting is exactly the weight given to
the shorter history. The unigram level interpolates with the uniform
distribution over the observed vocabulary and an unknown-word token,
which receives the unigram discount mass.

The Python estimator `fit_kneser_ney` in
[`qvr_lm.ngram`](../qvr_lm/ngram.py) reads each sentence once and holds
the counts in memory. When some $n_k$ is zero for $k\leq 4$, or an
estimated discount falls outside $(0,k)$, it uses the fallback discounts
$(0.5, 1, 1.5)$ for that order. That case is common in a corpus of only a
few sentences.

```python
from qvr_lm.ngram import BackoffNGram, fit_kneser_ney

model = fit_kneser_ney(["the child slept", "the child woke", "the dog slept"], order=3)
model.write_arpa("stories.arpa")
reopened = BackoffNGram.read_arpa("stories.arpa")
scores = reopened.token_scores("the dog woke")
```

An [ARPA file](https://cmusphinx.github.io/wiki/arpaformat/) lists, for
each stored n-gram $hw$, the base-10 logarithm of $p(w\mid h)$ and, for
each stored history, the base-10 logarithm of a backoff weight $b(h)$. A
query follows the backoff recursion of [Katz (1987)](https://doi.org/10.1109/TASSP.1987.1165125):

$$p(w\mid h)=\begin{cases}p_{\mathrm{stored}}(w\mid h) & \text{if } hw \text{ is listed,}\\ b(h)\,p(w\mid h') & \text{otherwise,}\end{cases}$$

with $b(h)=1$ for an unlisted history. Storing the interpolated
probability for each seen n-gram and $\gamma(h)$ as the backoff weight
makes this recursion reproduce the interpolated estimate, since an unseen
continuation receives only the lower-order term. A word outside the
vocabulary is scored as the unknown-word token.

`BackoffNGram.read_arpa` accepts text ARPA files, including files emitted
by KenLM's [`lmplz`](https://kheafield.com/code/kenlm/estimation/), and
checks the section counts against the header. `token_scores` reports for
each token the base-10 log probability, the order of the n-gram that
matched after backoff, and whether the token was out of vocabulary, with
a final end-of-sentence prediction by default. `log_mass` multiplies the
sentence score by $\log 10$ to give nats, the unit of the
[held-out evaluation](evaluation.qvr.md).

A count model's next-token distribution has the form that the
[autoregressive module](autoregressive.qvr.md) and the
[surprisal module](surprisal.qvr.md) expect, and the
[surprisal example](examples/surprisal.qvr.md) passes a fitted model to
both. The [recurrent model](recurrent.qvr.md) removes the bound on the
history by replacing the table of counts with a learned state.

## References

- Chen, S. F., & Goodman, J. (1996). An empirical study of smoothing techniques for language modeling. In *Proceedings of the 34th Annual Meeting of the Association for Computational Linguistics*, 310–318. [doi:10.3115/981863.981904](https://doi.org/10.3115/981863.981904)
- Chen, S. F., & Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. *Computer Speech & Language*, 13(4), 359–393. [doi:10.1006/csla.1999.0128](https://doi.org/10.1006/csla.1999.0128)
- Du, L., Torroba Hennigen, L., Pimentel, T., Meister, C., Eisner, J., & Cotterell, R. (2023). A measure-theoretic characterization of tight language models. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 9744–9770. [doi:10.18653/v1/2023.acl-long.543](https://doi.org/10.18653/v1/2023.acl-long.543)
- Heafield, K., Pouzyrevsky, I., Clark, J. H., & Koehn, P. (2013). Scalable modified Kneser-Ney language model estimation. In *Proceedings of the 51st Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, 690–696. [aclanthology.org/P13-2121](https://aclanthology.org/P13-2121/)
- Katz, S. M. (1987). Estimation of probabilities from sparse data for the language model component of a speech recognizer. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 35(3), 400–401. [doi:10.1109/TASSP.1987.1165125](https://doi.org/10.1109/TASSP.1987.1165125)
