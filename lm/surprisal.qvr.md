# Surprisal and entropy along a string

In *the keys to the cabinet are on the table*, a comprehender who has read
*the keys to the cabinet* can anticipate a plural verb, and *is* would be
less expected than *are* at that position. Surprisal theory quantifies this
expectation with the negative log probability of each word given the words
before it, and takes the processing difficulty at a word to increase with
that quantity ([Hale, 2001](https://doi.org/10.3115/1073336.1073357);
[Levy, 2008](https://doi.org/10.1016/j.cognition.2007.05.006)).
[Smith and Levy (2013)](https://doi.org/10.1016/j.cognition.2013.02.013) find
that reading times are approximately linear in it. A second quantity, the
entropy of the next-word distribution, measures how uncertain the
comprehender is before the word arrives.
[Pimentel et al. (2023)](https://doi.org/10.1162/tacl_a_00603) refer to it
as the *contextual entropy* and find that it predicts reading times beyond
surprisal.

Both quantities are functions of a next-symbol distribution. This module
computes them from the scoring function that
[`lm.autoregressive`](autoregressive.qvr.md) accepts, so that any model
exposing a next-symbol score with an explicit stop decision, such as an
[n-gram model](ngram.qvr.md), yields (i) a surprisal for each symbol of a
string and for its end; (ii) a surprisal for each word, when a word spans
several symbols; and (iii) the Shannon and Rényi entropies of the
distribution at each prefix. We first define the surprisal profile and its
aggregation into words, then the correction that word boundaries require
under some tokenizers, then the entropies. The
[worked example](examples/surprisal.qvr.md) evaluates each quantity for a
fitted bigram model.

## The surprisal profile of a string

Let $p(\cdot\mid w_{<t})$ be the next-symbol distribution after the prefix
$w_{<t}=w_1\cdots w_{t-1}$, with support in $\Sigma\cup\{\mathrm{EOS}\}$, where
$\mathrm{EOS}$ is the decision to stop. The
[*surprisal*](https://en.wikipedia.org/wiki/Information_content) of an
outcome $x$ in that context is

$$s(x\mid w_{<t}) = -\log p(x\mid w_{<t}),$$

measured in nats when the logarithm is natural. Dividing by $\log 2$ gives
bits.

```qvr
import std.data as D
import lm.distribution as M

export define bits(nats : Real) : Real !{} =
    return nats / log(2.0)

export define surprisal[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, prefix : D.List[A], symbol : D.Option[A]) : D.Option[Real] !{| rho} =
    let value <- next(prefix, symbol)
    case value
        D.None =>
            return D.None
        D.Some(score) =>
            return D.Some(0.0 - score)
```

As in [`lm.autoregressive`](autoregressive.qvr.md), `D.None` in the symbol
position asks about the stop decision, and `D.None` in the return position
of `next` denotes probability zero. An outcome with probability zero has
infinite surprisal, which {qvr:ref}`surprisal` reports as `D.None`.

The *surprisal profile* of a string $w=w_1\cdots w_n$ is the sequence of
$n+1$ surprisals

$$\bigl(s(w_1\mid\varepsilon),\ \ldots,\ s(w_n\mid w_{<n}),\ s(\mathrm{EOS}\mid w)\bigr).$$

By the chain rule, its sum is the surprisal of the complete string:

$$-\log p(w) = \sum_{t=1}^{n} s(w_t\mid w_{<t}) + s(\mathrm{EOS}\mid w).$$

Thus the total of a profile agrees with the negative of
[`log_mass`](autoregressive.qvr.md) for the same scoring function, and the
final entry separates the cost of ending the string from the cost of its
last symbol.

```qvr
define trace[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, seen : D.List[A], remaining : D.List[A]) : D.Option[D.List[Real]] !{| rho} =
    let prefix <- D.reverse[A](seen)
    case remaining
        D.Nil =>
            let end <- next(prefix, D.None)
            case end
                D.None =>
                    return D.None
                D.Some(score) =>
                    return D.Some(D.Cons(0.0 - score, D.Nil))
        D.Cons(token, tail) =>
            let value <- next(prefix, D.Some(token))
            case value
                D.None =>
                    return D.None
                D.Some(score) =>
                    let rest <- trace[A](next, D.Cons(token, seen), tail)
                    case rest
                        D.None =>
                            return D.None
                        D.Some(later) =>
                            return D.Some(D.Cons(0.0 - score, later))

export define profile[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, word : D.List[A]) : D.Option[D.List[Real]] !{| rho} =
    trace[A](next, D.Nil, word)

export define total(values : D.List[Real]) : Real !{} =
    D.fold_left[Real, Real](D.add_real, 0.0, values)
```

A profile exists only for a string with positive probability. If any
symbol of the string, or its end, has probability zero in its context,
{qvr:ref}`profile` returns `D.None` rather than a list containing an
infinite entry.

## From symbols to words

A model's symbols need not be words. Under a subword vocabulary, *cabinet*
might be encoded as *cab* followed by *inet*, and the quantity of interest
for a reading-time study is the surprisal of the word, not of either piece.
Suppose that a segmentation divides the $n$ symbols of $w$ into consecutive
words $u_1,\ldots,u_m$, where $u_k$ occupies positions $a_k,\ldots,b_k-1$.
Applying the chain rule within each word gives

$$s(u_k\mid u_{<k}) = \sum_{t=a_k}^{b_k-1} s(w_t\mid w_{<t}).$$

We describe the segmentation by the list of word lengths
$(b_1-a_1,\ldots,b_m-a_m)$. The function {qvr:ref}`words` returns $m+1$
values: one per word, followed by the surprisal of the stop decision. It
returns `D.None` unless every length is positive and the lengths sum to
exactly $n$, since a segmentation that omits or repeats a symbol would
assign the string a different total.

```qvr
record Taken {sum : Real, rest : D.List[Real]}

define take_sum(values : D.List[Real], count : Int, sum : Real) : D.Option[Taken] !{} =
    if count == 0 then
        return D.Some({sum = sum, rest = values})
    else
        case values
            D.Nil =>
                return D.None
            D.Cons(x, tail) =>
                take_sum(tail, count - 1, sum + x)

export define words(values : D.List[Real], lengths : D.List[Int]) : D.Option[D.List[Real]] !{} =
    case lengths
        D.Nil =>
            case values
                D.Cons(stop, D.Nil) =>
                    return D.Some(D.Cons(stop, D.Nil))
                _ =>
                    return D.None
        D.Cons(n, more) =>
            if n < 1 then
                return D.None
            else
                let taken <- take_sum(values, n, 0.0)
                case taken
                    D.None =>
                        return D.None
                    D.Some(t) =>
                        let later <- words(t.rest, more)
                        case later
                            D.None =>
                                return D.None
                            D.Some(tail) =>
                                return D.Some(D.Cons(t.sum, tail))
```

## Word boundaries that the next symbol reveals

A potential worry about this aggregation is that the symbols of a word do
not always determine where the word ends. Many subword vocabularies mark
the *beginning* of a word, for instance with a leading space. Under such a
vocabulary, after *cab* and *inet* the model has not yet committed to the
word *cabinet*: the next symbol might continue the word, as in
*cabinetry*. The product of the two symbol probabilities is thus the
probability that the next word *begins with* *cabinet*, which is larger
than the probability that it *is* *cabinet*.
[Oh and Schuler (2024)](https://doi.org/10.18653/v1/2024.emnlp-main.202) and
[Pimentel and Meister (2024)](https://doi.org/10.18653/v1/2024.emnlp-main.1020)
identify this confound and derive the correction.

Let $\Sigma_{\mathrm{b}}\subseteq\Sigma$ be the symbols that begin a word, and
let the *boundary mass* after a prefix be the probability that the next
outcome starts a new word or ends the string:

$$B(w_{<t}) = p(\mathrm{EOS}\mid w_{<t}) + \sum_{x\in\Sigma_{\mathrm{b}}} p(x\mid w_{<t}).$$

For a word $u_k$ occupying positions $a_k,\ldots,b_k-1$, the probability
that the next word is exactly $u_k$ is the symbol product multiplied by
$B(w_{<b_k})/B(w_{<a_k})$
([Pimentel and Meister, 2024, Theorem 2](https://doi.org/10.18653/v1/2024.emnlp-main.1020)).
Writing $\beta_t=-\log B(w_{<t})$ for the *boundary surprisal* at position
$t$, the corrected word surprisal is

$$s_{\mathrm{b}}(u_k\mid u_{<k}) = \sum_{t=a_k}^{b_k-1} s(w_t\mid w_{<t}) + \beta_{b_k} - \beta_{a_k},$$

and the corrected surprisal of ending the string after the last word is
$s(\mathrm{EOS}\mid w)-\beta_{n+1}$. The corrections telescope, so the
corrected values sum to $-\log p(w)-\beta_1$. When every string begins with
a word-initial symbol, $\beta_1=0$ and the two aggregations distribute the
same total differently across words.

```qvr
define boundary_mass[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, prefix : D.List[A], initial : D.List[A], sum : D.Option[Real]) : D.Option[Real] !{| rho} =
    case initial
        D.Nil =>
            let end <- next(prefix, D.None)
            M.log_add(sum, end)
        D.Cons(symbol, tail) =>
            let value <- next(prefix, D.Some(symbol))
            let partial <- M.log_add(sum, value)
            boundary_mass[A](next, prefix, tail, partial)

define boundary_trace[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, seen : D.List[A], remaining : D.List[A], initial : D.List[A]) : D.Option[D.List[Real]] !{| rho} =
    let prefix <- D.reverse[A](seen)
    let mass <- boundary_mass[A](next, prefix, initial, D.None)
    case mass
        D.None =>
            return D.None
        D.Some(score) =>
            case remaining
                D.Nil =>
                    return D.Some(D.Cons(0.0 - score, D.Nil))
                D.Cons(token, tail) =>
                    let rest <- boundary_trace[A](next, D.Cons(token, seen), tail, initial)
                    case rest
                        D.None =>
                            return D.None
                        D.Some(later) =>
                            return D.Some(D.Cons(0.0 - score, later))

export define boundary_surprisals[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, word : D.List[A], initial : D.List[A]) : D.Option[D.List[Real]] !{| rho} =
    boundary_trace[A](next, D.Nil, word, initial)
```

The list `initial` enumerates $\Sigma_{\mathrm{b}}$ without repetition.
{qvr:ref}`boundary_surprisals` returns the $n+1$ values
$\beta_1,\ldots,\beta_{n+1}$, or `D.None` when some prefix has boundary
mass zero. Given a profile, these values, and the word lengths,
{qvr:ref}`boundary_words` applies the correction to each word and to the
stop decision.

```qvr
define drop(values : D.List[Real], count : Int) : D.Option[D.List[Real]] !{} =
    if count == 0 then
        return D.Some(values)
    else
        case values
            D.Nil =>
                return D.None
            D.Cons(_, tail) =>
                drop(tail, count - 1)

export define boundary_words(values : D.List[Real], boundaries : D.List[Real], lengths : D.List[Int]) : D.Option[D.List[Real]] !{} =
    case (lengths, boundaries)
        (D.Nil, D.Cons(last, D.Nil)) =>
            case values
                D.Cons(stop, D.Nil) =>
                    return D.Some(D.Cons(stop - last, D.Nil))
                _ =>
                    return D.None
        (D.Cons(n, more), D.Cons(before, _)) =>
            if n < 1 then
                return D.None
            else
                let taken <- take_sum(values, n, 0.0)
                let moved <- drop(boundaries, n)
                case (taken, moved)
                    (D.Some(t), D.Some(D.Cons(after, following))) =>
                        let later <- boundary_words(t.rest, D.Cons(after, following), more)
                        case later
                            D.None =>
                                return D.None
                            D.Some(tail) =>
                                return D.Some(D.Cons(t.sum + after - before, tail))
                    _ =>
                        return D.None
        _ =>
            return D.None
```

While the correction recovers the word probability that the model implies,
it cannot repair a segmentation that disagrees with the vocabulary: it
assumes that each word starts with a symbol of $\Sigma_{\mathrm{b}}$ and
contains no other. For a vocabulary that marks the *end* of each word
instead, the last symbol of a word settles its boundary, and the
uncorrected {qvr:ref}`words` is already exact
([Pimentel and Meister, 2024, Theorem 1](https://doi.org/10.18653/v1/2024.emnlp-main.1020)).

## Uncertainty before the next symbol

The [Shannon entropy](https://en.wikipedia.org/wiki/Entropy_(information_theory))
of the next-symbol distribution after a prefix is its expected surprisal
([Shannon, 1948](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)):

$$H(w_{<t}) = -\sum_{x\in\Sigma\cup\{\mathrm{EOS}\}} p(x\mid w_{<t})\log p(x\mid w_{<t}),$$

with the convention $0\log 0=0$. It is zero when one outcome is certain
and at most $\log(|\Sigma|+1)$, attained by the uniform distribution. The
[Rényi entropy](https://en.wikipedia.org/wiki/R%C3%A9nyi_entropy) of order
$\alpha>0$, $\alpha\neq 1$, generalizes it
([Rényi, 1961](https://projecteuclid.org/euclid.bsmsp/1200512181)):

$$H_\alpha(w_{<t}) = \frac{1}{1-\alpha}\log\sum_{x\in\Sigma\cup\{\mathrm{EOS}\}} p(x\mid w_{<t})^{\alpha}.$$

As $\alpha\to 1$, $H_\alpha$ converges to $H$, and $H_\alpha$ is
nonincreasing in $\alpha$. Orders below one thus weight improbable
outcomes more heavily than the Shannon entropy does, and orders above one
weight them less. At $\alpha=2$, $H_2$ is the negative log probability that
two independent draws coincide.

We compute both from the list of log probabilities of the outcomes, with
`D.None` for an outcome of probability zero. The power sum is evaluated in
log space as $\log\sum_x \exp(\alpha\log p_x)$.

```qvr
define log_total(scores : D.List[D.Option[Real]], sum : D.Option[Real]) : D.Option[Real] !{} =
    case scores
        D.Nil =>
            return sum
        D.Cons(first, rest) =>
            let partial <- M.log_add(sum, first)
            log_total(rest, partial)

define expected_surprisal(scores : D.List[D.Option[Real]], sum : Real) : Real !{} =
    case scores
        D.Nil =>
            return sum
        D.Cons(D.None, rest) =>
            expected_surprisal(rest, sum)
        D.Cons(D.Some(score), rest) =>
            expected_surprisal(rest, sum - exp(score) * score)

define log_power_sum(scores : D.List[D.Option[Real]], order : Real, sum : D.Option[Real]) : D.Option[Real] !{} =
    case scores
        D.Nil =>
            return sum
        D.Cons(D.None, rest) =>
            log_power_sum(rest, order, sum)
        D.Cons(D.Some(score), rest) =>
            let partial <- M.log_add(sum, D.Some(order * score))
            log_power_sum(rest, order, partial)

export define distribution_entropy(scores : D.List[D.Option[Real]], order : Real) : D.Option[Real] !{} =
    let mass <- log_total(scores, D.None)
    case mass
        D.None =>
            return D.None
        D.Some(excess) =>
            if abs(excess) <= 0.000001 && order > 0.0 && (order - order) == 0.0 then
                if order == 1.0 then
                    let shannon <- expected_surprisal(scores, 0.0)
                    return D.Some(shannon)
                else
                    let powers <- log_power_sum(scores, order, D.None)
                    case powers
                        D.None =>
                            return D.None
                        D.Some(value) =>
                            return D.Some(value / (1.0 - order))
            else
                return D.None
```

An entropy is defined only for a probability distribution.
{qvr:ref}`distribution_entropy` thus returns `D.None` when the masses do
not sum to one within $10^{-6}$ in log space, and when the order is
nonpositive or not finite. This check also detects an alphabet that omits
an outcome with positive probability or lists one twice, though it cannot
detect two such errors that happen to cancel.

To apply these definitions to a next-symbol model, the caller enumerates
the alphabet $\Sigma$ as a list. The stop decision is always included as
one further outcome.

```qvr
define outcomes[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, prefix : D.List[A], alphabet : D.List[A]) : D.List[D.Option[Real]] !{| rho} =
    case alphabet
        D.Nil =>
            let end <- next(prefix, D.None)
            return D.Cons(end, D.Nil)
        D.Cons(symbol, tail) =>
            let value <- next(prefix, D.Some(symbol))
            let rest <- outcomes[A](next, prefix, tail)
            return D.Cons(value, rest)

export define renyi_entropy[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, prefix : D.List[A], alphabet : D.List[A], order : Real) : D.Option[Real] !{| rho} =
    let scores <- outcomes[A](next, prefix, alphabet)
    distribution_entropy(scores, order)

export define entropy[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, prefix : D.List[A], alphabet : D.List[A]) : D.Option[Real] !{| rho} =
    renyi_entropy[A](next, prefix, alphabet, 1.0)
```

The *entropy profile* of a string pairs each entry of its surprisal
profile with the entropy of the distribution from which that entry was
drawn. It has $n+1$ entries, $H(\varepsilon),\ldots,H(w)$, and it is defined
for any string whose prefixes the model can score, including a string
whose own probability is zero.

```qvr
define entropy_trace[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, seen : D.List[A], remaining : D.List[A], alphabet : D.List[A], order : Real) : D.Option[D.List[Real]] !{| rho} =
    let prefix <- D.reverse[A](seen)
    let here <- renyi_entropy[A](next, prefix, alphabet, order)
    case here
        D.None =>
            return D.None
        D.Some(value) =>
            case remaining
                D.Nil =>
                    return D.Some(D.Cons(value, D.Nil))
                D.Cons(token, tail) =>
                    let rest <- entropy_trace[A](next, D.Cons(token, seen), tail, alphabet, order)
                    case rest
                        D.None =>
                            return D.None
                        D.Some(later) =>
                            return D.Some(D.Cons(value, later))

export define entropies[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, word : D.List[A], alphabet : D.List[A], order : Real) : D.Option[D.List[Real]] !{| rho} =
    entropy_trace[A](next, D.Nil, word, alphabet, order)
```

## A two-symbol illustration

Consider the model of the [autoregressive module](autoregressive.qvr.md)
in which the first draw is *a* or the stop with probability one half each,
*a* is followed by *b* with probability three quarters and by the stop
otherwise, and *ab* always stops. The profile of *ab* is
$(\log 2,\ \log\tfrac{4}{3},\ 0)$, with total $-\log\tfrac{3}{8}$. The
entropy before the first symbol is one bit, and after *a* it is
$-\tfrac{3}{4}\log_2\tfrac{3}{4}-\tfrac{1}{4}\log_2\tfrac{1}{4}\approx 0.811$
bits.

```qvr
define transition(prefix : D.List[Int], token : D.Option[Int]) : D.Option[Real] !{} =
    case (prefix, token)
        (D.Nil, D.Some(0)) =>
            return D.Some(log(0.5))
        (D.Nil, D.None) =>
            return D.Some(log(0.5))
        (D.Cons(0, D.Nil), D.Some(1)) =>
            return D.Some(log(0.75))
        (D.Cons(0, D.Nil), D.None) =>
            return D.Some(log(0.25))
        (D.Cons(0, D.Cons(1, D.Nil)), D.None) =>
            return D.Some(0.0)
        (_, _) =>
            return D.None

define ab() : D.List[Int] !{} =
    return D.Cons(0, D.Cons(1, D.Nil))

define both_symbols() : D.List[Int] !{} =
    return D.Cons(0, D.Cons(1, D.Nil))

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

define size(values : D.Option[D.List[Real]]) : Int !{} =
    case values
        D.None =>
            return -1
        D.Some(list) =>
            D.length[Real](list)

define profile_entry(index : Int) : Real !{} =
    let word <- ab()
    let values <- profile[Int](transition, word)
    entry(values, index)

define profile_total() : Real !{} =
    let word <- ab()
    let values <- profile[Int](transition, word)
    case values
        D.None =>
            return -1.0
        D.Some(list) =>
            total(list)

define impossible() : Int !{} =
    let values <- profile[Int](transition, D.Cons(1, D.Nil))
    size(values)

test "a profile lists each symbol and the stop, and sums to the string surprisal" [numbers=float64] =
    expect profile_entry(0) == 0.6931471805599453 within 1e-10
    expect profile_entry(1) == 0.2876820724517809 within 1e-10
    expect profile_entry(2) == 0.0 within 1e-10
    expect profile_total() == 0.9808292530117262 within 1e-10
    expect bits(profile_entry(0)) == 1.0 within 1e-10
    expect impossible() == -1
```

Treating *ab* as a single word leaves two entries, the word and the stop.
A segmentation that covers only one of the two symbols, or that contains
an empty word, is rejected.

```qvr
define grouped(lengths : D.List[Int], index : Int) : Real !{} =
    let word <- ab()
    let values <- profile[Int](transition, word)
    case values
        D.None =>
            return -1.0
        D.Some(list) =>
            let merged <- words(list, lengths)
            entry(merged, index)

define grouped_size(lengths : D.List[Int]) : Int !{} =
    let word <- ab()
    let values <- profile[Int](transition, word)
    case values
        D.None =>
            return -1
        D.Some(list) =>
            let merged <- words(list, lengths)
            size(merged)

test "word surprisals sum the symbols of each word and keep the stop apart" [numbers=float64] =
    expect grouped(D.Cons(2, D.Nil), 0) == 0.9808292530117262 within 1e-10
    expect grouped(D.Cons(2, D.Nil), 1) == 0.0 within 1e-10
    expect grouped_size(D.Cons(1, D.Cons(1, D.Nil))) == 3
    expect grouped_size(D.Cons(1, D.Nil)) == -1
    expect grouped_size(D.Cons(3, D.Nil)) == -1
    expect grouped_size(D.Cons(2, D.Cons(0, D.Nil))) == -1
    expect grouped_size(D.Cons(1, D.Cons(1, D.Cons(1, D.Nil)))) == -1
```

Now let *a* be the only word-initial symbol, so that *b* continues a word.
Before the first symbol the boundary mass is one. After *a* it is the stop
probability, one quarter, since *b* would continue the word. The word *a*
thus has corrected surprisal $\log 2+\log 4$: it must be drawn and then not
continued. The word *ab* has corrected surprisal $-\log\tfrac{3}{8}$, since
*ab* always stops.

```qvr
define word_starts() : D.List[Int] !{} =
    return D.Cons(0, D.Nil)

define corrected(word : D.List[Int], lengths : D.List[Int], index : Int) : Real !{} =
    let values <- profile[Int](transition, word)
    let starts <- word_starts()
    let boundaries <- boundary_surprisals[Int](transition, word, starts)
    case (values, boundaries)
        (D.Some(list), D.Some(marks)) =>
            let merged <- boundary_words(list, marks, lengths)
            entry(merged, index)
        _ =>
            return -1.0

define mismatched() : Int !{} =
    let merged <- boundary_words(D.Cons(1.0, D.Cons(0.5, D.Nil)), D.Cons(0.0, D.Nil), D.Cons(1, D.Nil))
    size(merged)

test "the boundary correction charges a word for not being continued" [numbers=float64] =
    expect corrected(D.Cons(0, D.Nil), D.Cons(1, D.Nil), 0) == 2.0794415416798357 within 1e-10
    expect corrected(D.Cons(0, D.Nil), D.Cons(1, D.Nil), 1) == 0.0 within 1e-10
    expect corrected(D.Cons(0, D.Cons(1, D.Nil)), D.Cons(2, D.Nil), 0) == 0.9808292530117262 within 1e-10
    expect corrected(D.Cons(0, D.Cons(1, D.Nil)), D.Cons(2, D.Nil), 1) == 0.0 within 1e-10
    expect mismatched() == -1
```

The uncorrected surprisal of the one-symbol word *a* is $\log 2$, the
surprisal of a word that *begins with* *a*. The corrected values for *a*
and its stop sum to $\log 8$, the surprisal of the complete string *a*.

```qvr
define uncertainty(prefix : D.List[Int], order : Real) : Real !{} =
    let symbols <- both_symbols()
    let value <- renyi_entropy[Int](transition, prefix, symbols, order)
    or_negative(value)

define incomplete() : D.Option[Real] !{} =
    entropy[Int](transition, D.Nil, D.Cons(1, D.Nil))

define repeated() : D.Option[Real] !{} =
    entropy[Int](transition, D.Nil, D.Cons(0, D.Cons(0, D.Nil)))

define nonpositive_order() : D.Option[Real] !{} =
    let symbols <- both_symbols()
    renyi_entropy[Int](transition, D.Nil, symbols, 0.0)

define entropy_entry(index : Int) : Real !{} =
    let word <- ab()
    let symbols <- both_symbols()
    let values <- entropies[Int](transition, word, symbols, 1.0)
    entry(values, index)

test "entropies require a normalized distribution and a positive order" [numbers=float64] =
    expect bits(uncertainty(D.Nil, 1.0)) == 1.0 within 1e-10
    expect uncertainty(D.Cons(0, D.Nil), 1.0) == 0.5623351446188083 within 1e-10
    expect uncertainty(D.Cons(0, D.Nil), 2.0) == 0.4700036292457356 within 1e-10
    expect uncertainty(D.Cons(0, D.Nil), 0.5) == 0.6238107163648713 within 1e-10
    expect incomplete() == D.None
    expect repeated() == D.None
    expect nonpositive_order() == D.None
    expect entropy_entry(0) == 0.6931471805599453 within 1e-10
    expect entropy_entry(1) == 0.5623351446188083 within 1e-10
    expect entropy_entry(2) == 0.0 within 1e-10
```

After *a*, the three orders give $H_{1/2}>H>H_2$, as the monotonicity in
$\alpha$ requires.

## Checkpoints and text

The Python module [`qvr_lm.surprisal`](../qvr_lm/surprisal.py) computes
the same quantities as differentiable tensors.
`surprisal_profile(model, word)` accepts any `AutoregressiveLM`, including
the conditional distribution that a causal or encoder–decoder
[checkpoint](checkpoint.qvr.md) exposes through `as_distribution`, and
returns the surprisal, the entropy of the chosen order, and, when the
caller supplies the word-initial IDs, the boundary surprisal at each
position. `text_surprisals(checkpoint, text)` tokenizes a text, assigns
each token to the whitespace-delimited word containing it, and returns one
surprisal per word together with the stop.

```python
from qvr_lm import Checkpoint
from qvr_lm.surprisal import text_surprisals, whitespace_initial

lm = Checkpoint.from_pretrained(
    "roneneldan/TinyStories-1M",
    revision="77f1b168e219585646439073245fe87e56b3023e",
)
starts = whitespace_initial(lm.tokenizer)
reading = text_surprisals(lm, " The keys to the cabinet are here.", word_initial=starts)
per_word = dict(zip(reading.words, reading.bits().tolist()))
```

The leading space gives the first word the same marker as the others, so
that every word begins with a member of the boundary set. Without
`word_initial`, the function returns the uncorrected sums.

Surprisal and entropy are properties of a model and a tokenization, and
[held-out cross entropy](evaluation.qvr.md) is the mean of the first over
a corpus. The [autoregressive module](autoregressive.qvr.md) defines the
string probability that a profile decomposes, and the
[n-gram](ngram.qvr.md) and [recurrent](recurrent.qvr.md) modules provide
next-symbol distributions to which these functions apply directly.

## References

- Hale, J. (2001). A probabilistic Earley parser as a psycholinguistic model. In *Second Meeting of the North American Chapter of the Association for Computational Linguistics*, 1–8. [doi:10.3115/1073336.1073357](https://doi.org/10.3115/1073336.1073357)
- Levy, R. (2008). Expectation-based syntactic comprehension. *Cognition*, 106(3), 1126–1177. [doi:10.1016/j.cognition.2007.05.006](https://doi.org/10.1016/j.cognition.2007.05.006)
- Oh, B.-D., & Schuler, W. (2024). Leading whitespaces of language models' subword vocabulary pose a confound for calculating word probabilities. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 3464–3472. [doi:10.18653/v1/2024.emnlp-main.202](https://doi.org/10.18653/v1/2024.emnlp-main.202)
- Pimentel, T., & Meister, C. (2024). How to compute the probability of a word. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 18358–18375. [doi:10.18653/v1/2024.emnlp-main.1020](https://doi.org/10.18653/v1/2024.emnlp-main.1020)
- Pimentel, T., Meister, C., Wilcox, E. G., Levy, R. P., & Cotterell, R. (2023). On the effect of anticipation on reading times. *Transactions of the Association for Computational Linguistics*, 11, 1624–1642. [doi:10.1162/tacl_a_00603](https://doi.org/10.1162/tacl_a_00603)
- Rényi, A. (1961). On measures of entropy and information. In *Proceedings of the Fourth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 547–561. [projecteuclid.org/euclid.bsmsp/1200512181](https://projecteuclid.org/euclid.bsmsp/1200512181)
- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System Technical Journal*, 27(3), 379–423. [doi:10.1002/j.1538-7305.1948.tb01338.x](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x)
- Smith, N. J., & Levy, R. (2013). The effect of word predictability on reading time is logarithmic. *Cognition*, 128(3), 302–319. [doi:10.1016/j.cognition.2013.02.013](https://doi.org/10.1016/j.cognition.2013.02.013)
