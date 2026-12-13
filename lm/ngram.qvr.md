# How much of the preceding sentence does a count model retain?

Suppose that *the dog sleeps* and *the child sleeps* are equally frequent.
A bigram model can distinguish the two histories when it predicts *sleeps*,
but once it has seen *sleeps*, both sentences have the same distribution
over continuations. In a model of order $n$, this equivalence holds for any
two histories with the same final $n-1$ tokens. The [counts in a
two-sentence corpus](examples/counts.qvr.md) give explicit probabilities
for such histories. A [recurrent model](recurrent.qvr.md) can distinguish
longer histories through its hidden state.

We count the end of each sentence as one prediction, including when the
sentence is empty. For a vocabulary of size $V$, the ordinary tokens have
IDs from $0$ through $V-1$ and the end of the sentence has ID $V$. The
empty history identifies the start of a sentence for orders above one.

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

## Estimating the conditional distribution

The entry for a history $h$ holds its number of predictions $c(h)$.
The entry for a token $w$ and that history holds $c(h,w)$, the number of
those predictions whose observed continuation was $w$. We store each
history in reverse order so that adding the latest token places it at the
head of the list. The public scoring functions take sentences and prefixes
in reading order.

Given a second corpus encoded with the same vocabulary, {qvr:ref}`update`
adds its counts to those from the first. Thus a corpus may be divided into
batches at sentence boundaries without changing the estimated distribution.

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

## Scoring a continuation

Additive smoothing assigns each possible outcome a pseudocount of
$\alpha>0$, yielding $(c(h,w)+\alpha)/(c(h)+(V+1)\alpha)$. This gives
probability $1/(V+1)$ to each continuation of a history absent from
training. Thus two tokens absent after a given history receive the same
probability there, even if one occurs much more often elsewhere in the
corpus. [Chen and Goodman (1996, §§1.1–2)](https://aclanthology.org/P96-1041/)

To include unknown words in this distribution, reserve an ordinary token ID
for them when encoding the corpus. The model can then learn which histories
tend to precede a word outside the vocabulary.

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

The log probability of a complete sentence includes one final term for its
end. Summing the individual log probabilities also allows us to score a
long sentence whose probability would underflow in floating point if we
multiplied the terms first.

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

Suppose a history occurs ten times. If all ten continuations differ, the
observed frequencies give us less reason to expect another occurrence of
a particular continuation than if all ten instances have the same
continuation. In *one-count smoothing*, the number of successor types seen
exactly once after $h$, denoted $n_1(h)$, determines how strongly to weight
observations from shorter histories. Let $a_h=\gamma(n_1(h)+\beta)$.
The estimated probability of $w$ after $h$ is
$(c(h,w)+a_h p(w\mid h'))/(c(h)+a_h)$, where $h'$ drops the oldest token.
For the empty history the lower-order distribution is uniform over the
vocabulary and the end token. An unobserved history inherits its estimate
from the next shorter history. [Chen and Goodman (1996, §§3.2, 4.2.6)](https://aclanthology.org/P96-1041/)

The estimator counts every suffix of a history, padding the start of a
sentence with $n-1$ boundary markers. Only ordinary tokens and the end
token can be predicted. The two positive smoothing parameters are shared
across orders here. To choose their values on held-out sentences, compare
the summed log probabilities returned by `one_count_log_probability`.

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

On the first observation of $(h,w)$ the number of singletons increases
by one, and on the second it decreases by one. Further occurrences
increase the count of $(h,w)$ alone. Tracking these changes during
training allows a query to visit just the suffixes of its own history.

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

For either estimator, every history assigns positive probability to the
end token. Since a finite vocabulary and fixed order admit only finitely
many histories, these probabilities have a positive minimum. Thus both
estimators terminate with probability one, a special case of the
finite-state criterion for tightness. [Du et al. (2023, Thm. 5.3)](https://aclanthology.org/2023.acl-long.543/)

## Modified Kneser–Ney and ARPA files

When the context *the child* is unseen, an estimator can consult how
widely *slept* occurs across left contexts. In modified Kneser–Ney
smoothing, lower orders use the number of distinct predecessors of
an n-gram, with raw counts at the highest order and for n-grams
beginning at the sentence boundary. Each order estimates three
discounts for counts of one, two, and at least three. The discount
mass weights the next shorter history. [Heafield et al. (2013, §§3.2–3.5)](https://aclanthology.org/P13-2121/)

The Python estimator reads each sentence once and holds the observed
counts in memory. It uses fallback discounts when the count-of-counts
estimates fall outside their admissible ranges or the requisite
counts are missing. That case is common in a corpus with only a few
sentences.

```python
from qvr_lm.ngram import BackoffNGram, fit_kneser_ney

model = fit_kneser_ney(["the child slept", "the child woke", "the dog slept"], order=3)
model.write_arpa("stories.arpa")
reopened = BackoffNGram.read_arpa("stories.arpa")
scores = reopened.token_scores("the dog woke")
```

The reader accepts text ARPA files, including files emitted by KenLM's
`lmplz`. `token_scores` reports the base-10 log probability, the
matched order after backoff, and the unknown-word flag, including a
final end-of-sentence prediction by default. `log_mass` converts the
sentence score to nats for [held-out evaluation](evaluation.qvr.md).
[KenLM estimation guide](https://kheafield.com/code/kenlm/estimation/)
