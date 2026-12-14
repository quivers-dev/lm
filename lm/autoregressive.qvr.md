# A next-symbol model with explicit termination

A model with a next-symbol distribution can answer two different questions
about *the child slept*. One is how probable it is that a generated string
*begins* with these words. The other is how probable it is that the
generated string *is* these words, which also requires the model to stop
after *slept*. The two differ by exactly one factor, and conflating them
compares a sentence with the set of its continuations.

This module computes both quantities, and draws strings, from a single
caller-supplied function: the log probability of the next symbol, or of
stopping, given a prefix. A model with a bounded
[n-gram history](ngram.qvr.md) and a model whose state depends on the
entire prefix thus share one interface. We first define the two
probabilities and the condition under which they belong to a language
model, then the sampler, and then the Python counterpart.

## Prefix probability and string probability

Let $p(\cdot\mid w_{<t})$ be a distribution over $\Sigma\cup\{\mathrm{EOS}\}$
for every prefix $w_{<t}\in\Sigma^*$. For $w=w_1\cdots w_n$, define

$$\pi(w)=\prod_{t=1}^{n}p(w_t\mid w_{<t}),\qquad p(w)=\pi(w)\,p(\mathrm{EOS}\mid w).$$

The *prefix probability* $\pi(w)$ is the probability that generation
passes through $w$, and the *string probability* $p(w)$ is the
probability that it passes through $w$ and then stops. Since the
next-symbol distribution is normalized, $\pi$ satisfies

$$\pi(w)=p(w)+\sum_{x\in\Sigma}\pi(wx),$$

and unrolling this identity to depth $n$ gives

$$\sum_{|w|<n}p(w)=1-\sum_{|w|=n}\pi(w).$$

The total mass on finite strings is thus one exactly when the probability
of surviving $n$ steps vanishes as $n\to\infty$, that is, when the model
is *tight*. A uniform lower bound $p(\mathrm{EOS}\mid w)\geq\epsilon>0$ is
sufficient, since the survival probability is then at most
$(1-\epsilon)^n$ ([Du et al., 2023, Proposition 4.3](https://doi.org/10.18653/v1/2023.acl-long.543)). For a
tight model, $\pi(w)$ is the probability, under the language model itself,
of the event that a string begins with $w$.

The caller's scoring function takes a prefix in reading order and a
proposed next symbol. `D.None` in the symbol position requests the stop
probability, and `D.None` in the return position denotes a log
probability of $-\infty$. The helper `walk` accumulates the log factors
from left to right and returns `D.None` as soon as one of them is
$-\infty$.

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

To draw a string, the caller supplies `draw(prefix)`, which returns either
an ordinary symbol or `D.None` for the stop. A budget counts draws,
including the stop decision, so a string of $n$ symbols needs a budget of
at least $n+1$.

A sampler that exhausts its budget returns the unfinished prefix under a
separate constructor. This distinction matters for estimation. Only
`Stopped` values are samples from the language model, and discarding the
`Unfinished` ones would yield samples from the model *conditioned on*
finishing within the budget, whose distribution is $p(w)/\sum_{|v|<b}p(v)$
on strings shorter than the budget $b$ and is biased toward short strings.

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

## A worked distribution

For the two-symbol string *ab*, let the first draw be *a* or the stop
with probability one half each. After *a*, draw *b* with probability
three quarters and stop with probability one quarter. Every draw after
*ab* ends the string. Then

$$\pi(a)=\tfrac{1}{2},\qquad p(a)=\tfrac{1}{2}\cdot\tfrac{1}{4}=\tfrac{1}{8},\qquad p(ab)=\tfrac{1}{2}\cdot\tfrac{3}{4}\cdot 1=\tfrac{3}{8},$$

and with $p(\varepsilon)=\tfrac{1}{2}$ the three strings exhaust the mass.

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

## Next-symbol models in Python

The Python class `AutoregressiveLM(next_logits, vocabulary=V, stops=ids)`
in [`qvr_lm.autoregressive`](../qvr_lm/autoregressive.py) takes
unnormalized next-symbol logits over $V$ IDs and treats the listed IDs as
stops, summing their probabilities at the last step. With `max_length=L`
it forces a stop at length $L$, so that the probability of a string of
length $L$ equals its prefix probability and the model is tight by
construction. This model parameter differs from the budget of a
particular sampling call, which raises `SamplingLimit` instead of
changing the distribution.

A [checkpoint](checkpoint.qvr.md) exposes the same operations through
`as_distribution(context)`, including a conditional language model for a
fixed encoder input. The adapter uses the remaining context window as the
horizon when the model declares a finite position limit, and a caller can
set a smaller one. The [distribution checks](../checks/test_distributions.py)
compare the resulting complete-string scores and gradients against
teacher-forced predictions.

The [surprisal module](surprisal.qvr.md) reports the individual factors of
$p(w)$ and the entropy of each next-symbol distribution, the
[distribution module](distribution.qvr.md) sums string probabilities over
events, and the [n-gram](ngram.qvr.md) and [recurrent](recurrent.qvr.md)
modules supply next-symbol distributions that satisfy the tightness
condition above.

## References

- Du, L., Torroba Hennigen, L., Pimentel, T., Meister, C., Eisner, J., & Cotterell, R. (2023). A measure-theoretic characterization of tight language models. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 9744–9770. [doi:10.18653/v1/2023.acl-long.543](https://doi.org/10.18653/v1/2023.acl-long.543)
