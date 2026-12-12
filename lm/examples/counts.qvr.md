# Two sentences with the same first token

Let *dogs* have ID 0, *bark* ID 1, and *sleep* ID 2. In a corpus consisting
of *dogs bark* and *dogs sleep*, both observations after *dogs* are verbs.
With one pseudocount for each outcome, the probability of either verb in
this context is $2/6$, and the probability of ending the sentence is $1/6$. We can recover both
probabilities with the [n-gram estimator](../ngram.qvr.md).

```qvr
import lm.ngram as N
import std.data as D

define corpus() : D.List[D.List[Int]] !{} =
    return D.Cons(D.Cons(0, D.Cons(1, D.Nil)), D.Cons(D.Cons(0, D.Cons(2, D.Nil)), D.Nil))

define conditional(order : Int, prefix : D.List[Int], token : Int) : D.Option[Real] !{} =
    let data <- corpus()
    let fitted <- N.fit(order, 3, 1.0, data)
    case fitted
        D.None =>
            return D.None
        D.Some(model) =>
            N.probability(model, prefix, token)

test "a bigram counts each successor and includes the sentence boundary" =
    expect conditional(2, D.Cons(0, D.Nil), 1) == D.Some(1/3)
    expect conditional(2, D.Cons(0, D.Nil), 2) == D.Some(1/3)
    expect conditional(2, D.Cons(0, D.Nil), 3) == D.Some(1/6)
    expect conditional(2, D.Cons(0, D.Nil), 0) == D.Some(1/6)
    expect conditional(2, D.Nil, 0) == D.Some(1/2)
    expect conditional(2, D.Cons(1, D.Nil), 3) == D.Some(2/5)
```

A unigram pools the six predictions across both sentences, giving *dogs*
the same probability regardless of which tokens precede it. A trigram
distinguishes *bark* at the beginning of the sentence, a context absent
from the training corpus, from *dogs bark*, which precedes one end of
sentence.

```qvr
test "the length of the conditioning history changes the estimate" =
    expect conditional(1, D.Nil, 0) == D.Some(3/10)
    expect conditional(1, D.Cons(2, D.Nil), 3) == D.Some(3/10)
    expect conditional(3, D.Cons(1, D.Nil), 3) == D.Some(1/4)
    expect conditional(3, D.Cons(0, D.Cons(1, D.Nil)), 3) == D.Some(2/5)
    expect conditional(3, D.Cons(2, D.Cons(0, D.Cons(1, D.Nil))), 3) == D.Some(2/5)

test "boundaries cannot appear in the middle of a history" =
    expect conditional(2, D.Cons(3, D.Nil), 1) == D.None
    expect conditional(2, D.Nil, 4) == D.None
    expect conditional(2, D.Nil, -1) == D.None
```

An empty sentence contributes one observation of the end token at the
start, while an empty corpus provides no evidence about the frequency of
that token. With a one-word vocabulary and add-one smoothing, a model fit
to one empty sentence thus assigns twice as much probability to ending
immediately as to predicting the ordinary word.

```qvr
define empty_probability(data : D.List[D.List[Int]]) : D.Option[Real] !{} =
    let fitted <- N.fit(2, 1, 1.0, data)
    case fitted
        D.None =>
            return D.None
        D.Some(model) =>
            N.probability(model, D.Nil, 1)

test "empty sentences contribute exactly one prediction" =
    expect empty_probability(D.Cons(D.Nil, D.Nil)) == D.Some(2/3)
    expect empty_probability(D.Nil) == D.Some(1/2)

test "invalid settings and tokens yield no fitted model" =
    expect N.fit(0, 1, 1.0, D.Nil) == D.None
    expect N.fit(2, 0, 1.0, D.Nil) == D.None
    expect N.fit(2, 1, 0.0, D.Nil) == D.None
    expect N.fit(2, 1, 1.0, D.Cons(D.Cons(1, D.Nil), D.Nil)) == D.None

define large_pseudocount() : Real !{} =
    let fitted <- N.fit(1, 3, 1e308, D.Nil)
    case fitted
        D.None =>
            return -1.0
        D.Some(model) =>
            let value <- N.probability(model, D.Nil, 3)
            case value
                D.None =>
                    return -1.0
                D.Some(p) =>
                    return p

test "an empty corpus gives every outcome equal mass even at a large pseudocount" [numbers=float64] =
    expect large_pseudocount() == 0.25 within 1e-12
```

To score *dogs bark* under the bigram model we multiply three conditional
probabilities. The first token contributes $1/2$, the second $1/3$, and
the end $2/5$, so the probability of the complete sentence is $1/15$.

```qvr
define sentence_mass(tokens : D.List[Int]) : Real !{} =
    let data <- corpus()
    let fitted <- N.fit(2, 3, 1.0, data)
    case fitted
        D.None =>
            return -1.0
        D.Some(model) =>
            let value <- N.log_probability(model, tokens)
            case value
                D.None =>
                    return -1.0
                D.Some(score) =>
                    return exp(score)

test "the sequence score includes its final stop" [numbers=float64] =
    expect sentence_mass(D.Cons(0, D.Cons(1, D.Nil))) == 1/15 within 1e-12
    expect sentence_mass(D.Nil) == 1/6 within 1e-12
    expect sentence_mass(D.Cons(9, D.Nil)) == -1.0 within 1e-12
```

## Adding a second corpus

If each sentence is its own batch, estimating the model on the first batch
and updating it on the second should recover the counts of the pooled corpus.

```qvr
define probability_in_batches(prefix : D.List[Int], token : Int) : D.Option[Real] !{} =
    let first = D.Cons(0, D.Cons(1, D.Nil))
    let second = D.Cons(0, D.Cons(2, D.Nil))
    let initial <- N.fit(2, 3, 0.5, D.Cons(first, D.Nil))
    case initial
        D.None =>
            return D.None
        D.Some(model) =>
            let both <- N.update(model, D.Cons(second, D.Nil))
            case both
                D.None =>
                    return D.None
                D.Some(result) =>
                    N.probability(result, prefix, token)

test "a second batch retains the frequencies from both corpora" =
    expect probability_in_batches(D.Cons(0, D.Nil), 1) == D.Some(3/8)
    expect probability_in_batches(D.Cons(0, D.Nil), 2) == D.Some(3/8)
    expect probability_in_batches(D.Nil, 0) == D.Some(5/8)
```

## How much weight does a shorter history receive?

Among the six observations in the corpus, *bark* and *sleep* each occur
once. With $\beta=\gamma=1$, the unigram estimate distributes three extra
counts uniformly among four outcomes. Thus *bark* has unigram probability
$(1+3/4)/9=7/36$. After *dogs*, both verbs are singletons, and
[one-count smoothing](../ngram.qvr.md#interpolating-successively-shorter-histories)
assigns *bark* probability $(1+3(7/36))/5=19/60$.

```qvr
define one_count(order : Int, prefix : D.List[Int], token : Int) : Real !{} =
    let data <- corpus()
    let fitted <- N.fit_one_count(order, 3, 1.0, 1.0, data)
    case fitted
        D.None =>
            return -1.0
        D.Some(model) =>
            let score <- N.one_count_probability(model, prefix, token)
            case score
                D.None =>
                    return -1.0
                D.Some(p) =>
                    return p

test "one-count smoothing combines observed counts with the shorter history" [numbers=float64] =
    expect one_count(1, D.Nil, 1) == 7/36 within 1e-12
    expect one_count(2, D.Nil, 0) == 83/108 within 1e-12
    expect one_count(2, D.Cons(0, D.Nil), 1) == 19/60 within 1e-12
    expect one_count(2, D.Cons(0, D.Nil), 2) == 19/60 within 1e-12
    expect one_count(2, D.Cons(0, D.Nil), 0) == 11/60 within 1e-12
    expect one_count(2, D.Cons(0, D.Nil), 3) == 11/60 within 1e-12
    expect one_count(2, D.Cons(1, D.Nil), 3) == 29/54 within 1e-12

test "an unseen trigram history inherits the bigram distribution" [numbers=float64] =
    expect one_count(3, D.Cons(1, D.Cons(0, D.Nil)), 1) == 19/60 within 1e-12
    expect one_count(2, D.Cons(3, D.Nil), 1) == -1.0 within 1e-12
    expect one_count(2, D.Nil, 4) == -1.0 within 1e-12
```

The initial *dogs* occurs twice after the start marker. Its second
occurrence removes it from the singleton count for that history, even
when we fit the two sentences in separate batches.

```qvr
define updated_sentence(word : D.List[Int]) : Real !{} =
    let first = D.Cons(0, D.Cons(1, D.Nil))
    let second = D.Cons(0, D.Cons(2, D.Nil))
    let initial <- N.fit_one_count(2, 3, 1.0, 1.0, D.Cons(first, D.Nil))
    case initial
        D.None =>
            return -1.0
        D.Some(partial) =>
            let after <- N.update_one_count(partial, D.Cons(second, D.Nil))
            case after
                D.None =>
                    return -1.0
                D.Some(model) =>
                    let value <- N.one_count_log_probability(model, word)
                    case value
                        D.None =>
                            return -1.0
                        D.Some(score) =>
                            return exp(score)

test "online singleton counts and the final stop enter the string probability" [numbers=float64] =
    expect updated_sentence(D.Cons(0, D.Cons(1, D.Nil))) == (83/108) * (19/60) * (29/54) within 1e-12
    expect updated_sentence(D.Nil) == 11/108 within 1e-12
    expect updated_sentence(D.Cons(-1, D.Nil)) == -1.0 within 1e-12
    expect N.fit_one_count(1, 2, 0.0, 1.0, D.Nil) == D.None
    expect N.fit_one_count(1, 2, 1.0, 0.0, D.Nil) == D.None
    expect N.fit_one_count(0, 2, 1.0, 1.0, D.Nil) == D.None
    expect N.fit_one_count(2, 1, 1.0, 1.0, D.Cons(D.Cons(1, D.Nil), D.Nil)) == D.None
```
