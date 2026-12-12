# A next-symbol model with explicit termination

A model with a next-symbol distribution can answer two different questions
about a prefix $w$. Its *prefix probability* counts every string beginning
with $w$. Its *string probability* also requires the next draw to end the
string. For a model that stops almost surely, these are probabilities of
events under the same distribution on finite strings. A uniform positive
lower bound on the probability of stopping is one sufficient condition.
[Du et al. (2023, Proposition 4.3)](https://aclanthology.org/2023.acl-long.543/)

Pass a scoring function that takes a prefix in reading order and a proposed
next symbol. Here `D.None` in the symbol position requests the stop
probability. In the return position it denotes a log probability of
negative infinity. This lets one caller score a model with a bounded
[n-gram history](ngram.qvr.md) and another a model whose state depends
on the entire prefix.

```qvr
import std.data as D

define walk[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, seen : D.List[A], remaining : D.List[A], total : Real, stop : Bool) : D.Option[Real] !{| rho} =
    case remaining
        D.Nil =>
            if stop then
                let prefix <- D.reverse[A](seen)
                let end <- next(prefix, D.None)
                case end
                    D.None =>
                        return D.None
                    D.Some(score) =>
                        return D.Some(total + score)
            else
                return D.Some(total)
        D.Cons(token, tail) =>
            let prefix <- D.reverse[A](seen)
            let value <- next(prefix, D.Some(token))
            case value
                D.None =>
                    return D.None
                D.Some(score) =>
                    walk[A](next, D.Cons(token, seen), tail, total + score, stop)

export define prefix_log_mass[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, prefix : D.List[A]) : D.Option[Real] !{| rho} =
    walk[A](next, D.Nil, prefix, 0.0, false)

export define log_mass[A : Type](next : D.List[A] * D.Option[A] -> D.Option[Real] !{| rho}, word : D.List[A]) : D.Option[Real] !{| rho} =
    walk[A](next, D.Nil, word, 0.0, true)
```

## Sampling from the same law

The caller's `draw(prefix)` selects an ordinary symbol or ends the string.
A budget counts draws including the stop decision. A sampler that reaches
the budget returns its unfinished prefix explicitly. Thus only
`Stopped` values are samples of completed strings, and discarding budget
failures would condition the resulting sample on finishing in time.

```qvr
export family Draw[A : Type] : Type
    constructor Stopped : D.List[A] -> Draw[A]
    constructor Unfinished : D.List[A] -> Draw[A]

define extend[A : Type](draw : D.List[A] -> D.Option[A] !{| rho}, seen : D.List[A], left : Int) : Draw[A] !{| rho} =
    let prefix <- D.reverse[A](seen)
    if left <= 0 then
        return Unfinished(prefix)
    else
        let step <- draw(prefix)
        case step
            D.None =>
                return Stopped(prefix)
            D.Some(token) =>
                extend[A](draw, D.Cons(token, seen), left - 1)

export define sample[A : Type](draw : D.List[A] -> D.Option[A] !{| rho}, budget : Int) : Draw[A] !{| rho} =
    extend[A](draw, D.Nil, budget)
```

The Python `AutoregressiveLM(next_logits, vocabulary=V, stops=ids)` takes
unnormalized next-symbol logits and sums over the specified stop IDs in
the last step. With `max_length=L` it forces a stop at length $L$, so
the probability of a length-$L$ string includes every path that reaches
that prefix. This model parameter differs from the budget on a particular
sampling call. A [checkpoint](checkpoint.qvr.md) can expose the same
operations, including a conditional language model for a fixed encoder
input. The adapter uses the remaining context window as a horizon when
the model declares a finite position limit. A caller can set a smaller
horizon explicitly. The [tests](../checks/test_distributions.py) compare the resulting
complete-string gradients and scores against teacher-forced predictions.

```qvr
define draw_once(prefix : D.List[Int]) : D.Option[Int] !{} =
    case prefix
        D.Nil =>
            return D.Some(7)
        D.Cons(_, _) =>
            return D.None

define completed(budget : Int) : Bool !{} =
    let result <- sample[Int](draw_once, budget)
    case result
        Stopped(_) =>
            return true
        Unfinished(_) =>
            return false

test "drawing the last token and drawing the stop symbol are separate decisions" =
    expect completed(2)
    expect not completed(1)
```

For a two-token string *ab*, let the initial probability of *a* be one
half. After *a*, draw *b* with probability three quarters and stop with
probability one quarter. Every draw
after *ab* ends the string. Thus the prefix *a* has probability one half,
while the complete string *a* has probability one eighth.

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

define one(prefix : Bool) : Real !{} =
    let words = D.Cons(0, D.Nil)
    if prefix then
        let mass <- prefix_log_mass[Int](transition, words)
        ordinary_mass(mass)
    else
        let mass <- log_mass[Int](transition, words)
        ordinary_mass(mass)

define ordinary_mass(mass : D.Option[Real]) : Real !{} =
    case mass
        D.Some(score) =>
            return exp(score)
        D.None =>
            return 0.0

define two() : Real !{} =
    let mass <- log_mass[Int](transition, D.Cons(0, D.Cons(1, D.Nil)))
    ordinary_mass(mass)

test "the prefix includes its continuations and the string includes its stop" [numbers=float64] =
    expect one(true) == 0.5 within 1e-10
    expect one(false) == 0.125 within 1e-10
    expect two() == 0.375 within 1e-10
```
