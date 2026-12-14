# How surprising is the verb after an intervening noun?

In *the keys to the cabinet are here*, the verb agrees with *keys*, though
the noun immediately before it is singular. A model that conditions on one
preceding token has seen *cabinet* followed by *is* more often than by
*are*, and so it should find the grammatical verb the more surprising of
the two. A model that retains the whole subject should show the opposite
pattern. We test both predictions with the
[surprisal functions](../surprisal.qvr.md) and two
[additively smoothed n-gram models](../ngram.qvr.md) fitted to the same
five sentences.

## A corpus with a subword

The vocabulary has nine symbols: *the* (0), *key* (1), *keys* (2), *cab*
(3), *is* (4), *are* (5), *here* (6), *to* (7), and *inet* (8). The word
*cabinet* is thus two symbols, *cab* followed by *inet*, and every other
word is one. The corpus contains *the key is here*, *the keys are here*,
two occurrences of *the cabinet is here*, and *the keys to the cabinet are
here*.

```qvr
import std.data as D
import lm.ngram as N
import lm.surprisal as S

define cabinet_is_here() : D.List[Int] !{} =
    return D.Cons(0, D.Cons(3, D.Cons(8, D.Cons(4, D.Cons(6, D.Nil)))))

define subject() : D.List[Int] !{} =
    return D.Cons(0, D.Cons(2, D.Cons(7, D.Cons(0, D.Cons(3, D.Cons(8, D.Nil))))))

define sentence() : D.List[Int] !{} =
    return D.Cons(0, D.Cons(2, D.Cons(7, D.Cons(0, D.Cons(3, D.Cons(8, D.Cons(5, D.Cons(6, D.Nil))))))))

define corpus() : D.List[D.List[Int]] !{} =
    let singular <- cabinet_is_here()
    let long <- sentence()
    return D.Cons(D.Cons(0, D.Cons(1, D.Cons(4, D.Cons(6, D.Nil)))), D.Cons(D.Cons(0, D.Cons(2, D.Cons(5, D.Cons(6, D.Nil)))), D.Cons(singular, D.Cons(singular, D.Cons(long, D.Nil)))))
```

The surprisal functions expect a score for a prefix and an optional next
symbol, in nats, with `D.None` requesting the stop decision. The n-gram
module instead returns a probability and encodes the end of the sentence
as the ID one past the vocabulary. The adapter `scored` translates between
the two conventions. It rejects an ordinary symbol whose ID equals the
vocabulary size, which would otherwise be read as the stop.

```qvr
define scored(model : N.Model, prefix : D.List[Int], symbol : D.Option[Int]) : D.Option[Real] !{} =
    case symbol
        D.None =>
            let p <- N.probability(model, prefix, model.vocabulary)
            log_of(p)
        D.Some(token) =>
            if token >= model.vocabulary then
                return D.None
            else
                let p <- N.probability(model, prefix, token)
                log_of(p)

define log_of(p : D.Option[Real]) : D.Option[Real] !{} =
    case p
        D.None =>
            return D.None
        D.Some(value) =>
            return D.Some(log(value))

define fitted(order : Int) : D.Option[N.Model] !{} =
    let data <- corpus()
    N.fit(order, 9, 0.1, data)

define or_negative(value : D.Option[Real]) : Real !{} =
    case value
        D.Some(x) =>
            return x
        D.None =>
            return -1.0

define entry(values : D.Option[D.List[Real]], index : Int) : Real !{} =
    case values
        D.None =>
            return -1.0
        D.Some(list) =>
            let found <- D.nth[Real](list, index)
            or_negative(found)

define total_of(values : D.Option[D.List[Real]]) : Real !{} =
    case values
        D.None =>
            return -1.0
        D.Some(list) =>
            S.total(list)
```

Each query below fits a model once and passes the surprisal functions a
local scoring function that closes over it. We compare a bigram model
with a model of order six, whose history of five symbols is long enough
to hold *keys to the cab inet*.

## The verb under a short and a long history

After *the keys to the cabinet*, the bigram model conditions on *inet*
alone. With $\alpha=0.1$ and ten outcomes, it assigns *is* probability
$2.1/4$ and *are* probability $1.1/4$, so the ungrammatical verb has
surprisal $0.644$ nats and the grammatical one $1.291$. The model of order
six conditions on *keys to the cab inet*, a history it has seen once,
followed by *are*: it assigns *are* probability $1.1/2$ and *is*
probability $0.1/2$.

```qvr
define verb_under(model : N.Model, token : Int) : Real !{} =
    let prefix <- subject()
    let value <- S.surprisal[Int](score, prefix, D.Some(token))
    or_negative(value)
where
    define score(prefix : D.List[Int], symbol : D.Option[Int]) : D.Option[Real] !{} =
        scored(model, prefix, symbol)

define verb(order : Int, token : Int) : Real !{} =
    let model <- fitted(order)
    case model
        D.None =>
            return -1.0
        D.Some(m) =>
            verb_under(m, token)

define misread_under(model : N.Model) : D.Option[Real] !{} =
    S.surprisal[Int](score, D.Nil, D.Some(9))
where
    define score(prefix : D.List[Int], symbol : D.Option[Int]) : D.Option[Real] !{} =
        scored(model, prefix, symbol)

define misread_stop() : D.Option[Real] !{} =
    let model <- fitted(2)
    case model
        D.None =>
            return D.Some(0.0)
        D.Some(m) =>
            misread_under(m)

test "the longer history reverses which verb is the more surprising" [numbers=float64] =
    expect verb(2, 5) == 1.2909841813155656 within 1e-9
    expect verb(2, 4) == 0.6443570163905132 within 1e-9
    expect verb(6, 5) == 0.5978370007556204 within 1e-9
    expect verb(6, 4) == 2.995732273553991 within 1e-9
    expect verb(2, 5) > verb(2, 4)
    expect verb(6, 5) < verb(6, 4)
    expect misread_stop() == D.None
```

This is the pattern that the two histories predict. The bigram model
prefers the verb that agrees with the adjacent noun, an error that
resembles agreement attraction, while the longer history recovers the
dependency on *keys*. The comparison holds for this corpus and this
smoothing constant, and a larger $\alpha$ would shrink both differences
toward zero.

## The profile and its total

The profile of the full sentence has nine entries, eight symbols and the
stop. Its sum is the negative log probability that the n-gram module
computes for the sentence directly.

```qvr
define direct(order : Int) : Real !{} =
    let words <- sentence()
    let model <- fitted(order)
    case model
        D.None =>
            return 1.0
        D.Some(m) =>
            let score <- N.log_probability(m, words)
            let value <- or_negative(score)
            return 0.0 - value

define profile_under(model : N.Model) : D.Option[D.List[Real]] !{} =
    let words <- sentence()
    S.profile[Int](score, words)
where
    define score(prefix : D.List[Int], symbol : D.Option[Int]) : D.Option[Real] !{} =
        scored(model, prefix, symbol)

define summed(order : Int) : Real !{} =
    let model <- fitted(order)
    case model
        D.None =>
            return -1.0
        D.Some(m) =>
            let values <- profile_under(m)
            total_of(values)

test "a profile sums to the negative log probability of the sentence" [numbers=float64] =
    expect summed(2) == 5.847209185388192 within 1e-9
    expect summed(2) == direct(2) within 1e-9
    expect summed(6) == 5.802665167393961 within 1e-9
    expect summed(6) == direct(6) within 1e-9
```

## The word *cabinet*

The seven words of the sentence have lengths $(1,1,1,1,2,1,1)$ in symbols.
Under the bigram model, the two symbols of *cabinet* have surprisals
$0.815$ and $0.255$, so the uncorrected word surprisal is $1.069$ nats.

Suppose now that every symbol except *inet* begins a word. Smoothing
leaves a small probability that *inet* follows *inet*, in which case the
word would not yet be complete, and a small probability that *inet*
follows *the*, in which case the word *the* would not be complete either.
The boundary correction moves these probabilities to the words they
belong to. The corrected surprisal of *cabinet* rises to $1.080$ nats, and
that of the preceding *the* falls from $0.598$ to $0.561$.

```qvr
define lengths() : D.List[Int] !{} =
    return D.Cons(1, D.Cons(1, D.Cons(1, D.Cons(1, D.Cons(2, D.Cons(1, D.Cons(1, D.Nil)))))))

define word_starts() : D.List[Int] !{} =
    return D.Cons(0, D.Cons(1, D.Cons(2, D.Cons(3, D.Cons(4, D.Cons(5, D.Cons(6, D.Cons(7, D.Nil))))))))

define plain_words() : D.Option[D.List[Real]] !{} =
    let spans <- lengths()
    let model <- fitted(2)
    case model
        D.None =>
            return D.None
        D.Some(m) =>
            let values <- profile_under(m)
            case values
                D.None =>
                    return D.None
                D.Some(list) =>
                    S.words(list, spans)

define boundaries_under(model : N.Model) : D.Option[D.List[Real]] !{} =
    let words <- sentence()
    let starts <- word_starts()
    S.boundary_surprisals[Int](score, words, starts)
where
    define score(prefix : D.List[Int], symbol : D.Option[Int]) : D.Option[Real] !{} =
        scored(model, prefix, symbol)

define boundaries() : D.Option[D.List[Real]] !{} =
    let model <- fitted(2)
    case model
        D.None =>
            return D.None
        D.Some(m) =>
            boundaries_under(m)

define corrected_words() : D.Option[D.List[Real]] !{} =
    let spans <- lengths()
    let marks <- boundaries()
    let model <- fitted(2)
    case (model, marks)
        (D.Some(m), D.Some(edges)) =>
            let values <- profile_under(m)
            case values
                D.None =>
                    return D.None
                D.Some(list) =>
                    S.boundary_words(list, edges, spans)
        _ =>
            return D.None

define words_then_stop() : D.List[D.List[Real]] !{} =
    let plain <- plain_words()
    let corrected <- corrected_words()
    let marks <- boundaries()
    case (plain, corrected, marks)
        (D.Some(a), D.Some(b), D.Some(c)) =>
            return D.Cons(a, D.Cons(b, D.Cons(c, D.Nil)))
        _ =>
            return D.Nil

define cell(row : Int, index : Int) : Real !{} =
    let rows <- words_then_stop()
    let chosen <- D.nth[D.List[Real]](rows, row)
    entry(chosen, index)

define row_total(row : Int) : Real !{} =
    let rows <- words_then_stop()
    let chosen <- D.nth[D.List[Real]](rows, row)
    total_of(chosen)

test "the boundary correction moves mass between adjacent words" [numbers=float64] =
    expect cell(0, 3) == 0.5978370007556204 within 1e-9
    expect cell(0, 4) == 1.0694002871930026 within 1e-9
    expect cell(0, 7) == 0.16251892949777494 within 1e-9
    expect cell(1, 3) == 0.56093244382017 within 1e-9
    expect cell(1, 4) == 1.0803293577251927 within 1e-9
    expect cell(1, 7) == 0.14571181118139365 within 1e-9
    expect cell(2, 0) == 0.016807118316380834 within 1e-9
    expect row_total(1) == row_total(0) - cell(2, 0) within 1e-9
    expect row_total(0) == summed(2) within 1e-9
```

The corrected values sum to the profile total less the boundary surprisal
before the first symbol. That surprisal is positive here only because
smoothing lets a sentence begin with *inet*, which no word-level string
can do.

## Uncertainty before the verb

The entropy of the next-symbol distribution after the subject measures how
strongly each model commits before the verb arrives. The bigram model has
seen *inet* three times and concentrates on *is* and *are*, giving $2.06$
bits. The longer history has been seen once, so additive smoothing leaves
more mass on the eight unseen outcomes and the entropy is $2.42$ bits,
even though this model assigns the observed verb the higher probability.

```qvr
define alphabet() : D.List[Int] !{} =
    return D.Cons(0, D.Cons(1, D.Cons(2, D.Cons(3, D.Cons(4, D.Cons(5, D.Cons(6, D.Cons(7, D.Cons(8, D.Nil)))))))))

define uncertainty_under(model : N.Model, order : Real) : Real !{} =
    let prefix <- subject()
    let symbols <- alphabet()
    let value <- S.renyi_entropy[Int](score, prefix, symbols, order)
    or_negative(value)
where
    define score(prefix : D.List[Int], symbol : D.Option[Int]) : D.Option[Real] !{} =
        scored(model, prefix, symbol)

define uncertainty(history : Int, order : Real) : Real !{} =
    let model <- fitted(history)
    case model
        D.None =>
            return -1.0
        D.Some(m) =>
            uncertainty_under(m, order)

define without_inet_under(model : N.Model) : D.Option[Real] !{} =
    let prefix <- subject()
    let starts <- word_starts()
    S.entropy[Int](score, prefix, starts)
where
    define score(prefix : D.List[Int], symbol : D.Option[Int]) : D.Option[Real] !{} =
        scored(model, prefix, symbol)

define without_inet() : D.Option[Real] !{} =
    let model <- fitted(2)
    case model
        D.None =>
            return D.Some(0.0)
        D.Some(m) =>
            without_inet_under(m)

test "surprisal and entropy can order two models differently" [numbers=float64] =
    expect S.bits(uncertainty(2, 1.0)) == 2.0646177528032563 within 1e-9
    expect S.bits(uncertainty(6, 1.0)) == 2.4192407046368487 within 1e-9
    expect uncertainty(2, 2.0) == 1.032122547399277 within 1e-9
    expect uncertainty(6, 2.0) == 1.1239300966523993 within 1e-9
    expect uncertainty(2, 2.0) < uncertainty(2, 1.0)
    expect without_inet() == D.None
```

Omitting *inet* from the alphabet leaves the enumerated masses short of
one, and the entropy is refused rather than computed for a different
distribution.

## Word surprisal from a checkpoint

The same quantities are available for a [checkpoint](../checkpoint.qvr.md)
in Python. `text_surprisals` aligns the tokens of a text with its
whitespace-delimited words by character offsets, and `word_initial`
requests the boundary correction.

```python
from qvr_lm import Checkpoint, text_surprisals, whitespace_initial

lm = Checkpoint.from_pretrained(
    "roneneldan/TinyStories-1M",
    revision="77f1b168e219585646439073245fe87e56b3023e",
)
starts = whitespace_initial(lm.tokenizer)
grammatical = text_surprisals(lm, " The keys to the cabinet are here.", word_initial=starts)
attracted = text_surprisals(lm, " The keys to the cabinet is here.", word_initial=starts)
difference = attracted.bits()[5] - grammatical.bits()[5]
```

A positive `difference` indicates that the checkpoint finds the verb that
agrees with the adjacent noun the more surprising one, as the model of
order six does above. The [Python checks](../../checks/test_surprisal.py)
compare each returned value with the checkpoint's own next-token
distributions.
