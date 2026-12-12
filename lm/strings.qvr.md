# Dependence among tokens without predicting them in order

Consider strings of length at least two, each containing only *a* or only
*b*. Once we know which kind of string we have, its first token gives us
no further information about its second. If we do not know the kind,
observing the first token identifies the second.

We can capture this dependence by choosing one latent class for an entire
string. We draw its length $L$ from a geometric distribution with stopping
probability $s$, choose a class $k$ with probability $w_k$, and draw each of
its $L$ tokens independently from the categorical distribution $e_k$.
The class is independent of length. The resulting model assigns an empty
string probability $s$, regardless of how the classes distribute their
probability across tokens.

Gu and colleagues use related conditional independence assumptions for
translation. They predict how many target positions each source token
accounts for, then condition every target position on this shared
assignment. Here the latent structure is just a class. We can thus sum
over all its values to obtain the probability of a particular string,
even when two classes could both have generated it. [Gu et al. (2018, §3.3)](https://arxiv.org/abs/1711.02281)

```qvr
import std.data as D

export record Component {weight : Real, emissions : D.List[Real]}
export record Model {stop : Real, components : D.List[Component]}

define scale_entries(entries : D.List[Real], scale : Real) : D.List[Real] !{} =
    case entries
        D.Nil =>
            return D.Nil
        D.Cons(x, tail) =>
            let rest <- scale_entries(tail, scale)
            return D.Cons(x / scale, rest)

define weight_maximum(weights : D.List[Real], largest : Real) : Real !{} =
    case weights
        D.Nil =>
            return largest
        D.Cons(w, tail) =>
            if w >= 0.0 && (w - w) == 0.0 then
                weight_maximum(tail, max(w, largest))
            else
                return -1.0

define probability_row(entries : D.List[Real]) : Bool !{} =
    case entries
        D.Nil =>
            return true
        D.Cons(x, tail) =>
            if x >= 0.0 && x <= 1.0 then
                probability_row(tail)
            else
                return false

define prepare(weights : D.List[Real], rows : D.List[D.List[Real]], width : Int) : D.Option[D.List[Component]] !{} =
    case (weights, rows)
        (D.Nil, D.Nil) =>
            return D.Some(D.Nil)
        (D.Cons(w, ws), D.Cons(row, rs)) =>
            let n <- D.length[Real](row)
            let good <- probability_row(row)
            let total <- D.fold_left[Real, Real](D.add_real, 0.0, row)
            if n == width && good && abs(total - 1.0) <= 0.000001 then
                let more <- prepare(ws, rs, width)
                case more
                    D.None =>
                        return D.None
                    D.Some(tail) =>
                        let normalized <- scale_entries(row, total)
                        return D.Some(D.Cons({weight = w, emissions = normalized}, tail))
            else
                return D.None
        _ =>
            return D.None

export define make(stop : Real, weights : D.List[Real], emissions : D.List[D.List[Real]]) : D.Option[Model] !{} =
    let largest <- weight_maximum(weights, 0.0)
    if stop > 0.0 && stop <= 1.0 && largest > 0.0 then
        case emissions
            D.Nil =>
                return D.None
            D.Cons(first, _) =>
                let width <- D.length[Real](first)
                if width <= 0 then
                    return D.None
                else
                    let scaled <- scale_entries(weights, largest)
                    let total <- D.fold_left[Real, Real](D.add_real, 0.0, scaled)
                    let normalized <- scale_entries(scaled, total)
                    let checked <- prepare(normalized, emissions, width)
                    case checked
                        D.None =>
                            return D.None
                        D.Some(components) =>
                            return D.Some({stop = stop, components = components})
    else
        return D.None
```

The components share a vocabulary whose token IDs index the emission
probabilities from zero. {qvr:ref}`make` accepts nonnegative relative
class weights with positive total mass. Each emission row specifies one
probability per token and must sum to one within $10^{-6}$, after which
we divide it by its sum. Thus a rounded row receives the same treatment
when we score a string as when we draw one.

## From length to string probability

For $L\geq 0$, the length distribution assigns mass $s(1-s)^L$.
At any given length, summing the string probabilities over all possible
strings sums each class's product distribution to one. Summing over
lengths then gives the geometric series with sum one.

```qvr
define power(base : Real, exponent : Int) : Real !{} =
    if exponent == 0 then
        return 1.0
    else
        let half <- power(base, exponent / 2)
        if (exponent / 2) * 2 == exponent then
            return half * half
        else
            return half * half * base

export define length_mass(model : Model, length : Int) : Real !{} =
    if length < 0 then
        return 0.0
    else
        let survival <- power(1.0 - model.stop, length)
        return model.stop * survival

define component_mass(row : D.List[Real], tokens : D.List[Int]) : Real !{} =
    case tokens
        D.Nil =>
            return 1.0
        D.Cons(token, tail) =>
            let entry <- D.nth[Real](row, token)
            case entry
                D.None =>
                    return 0.0
                D.Some(p) =>
                    let rest <- component_mass(row, tail)
                    return p * rest

define mixture_mass(components : D.List[Component], tokens : D.List[Int]) : Real !{} =
    case components
        D.Nil =>
            return 0.0
        D.Cons(c, tail) =>
            let mass <- component_mass(c.emissions, tokens)
            let rest <- mixture_mass(tail, tokens)
            return c.weight * mass + rest

export define probability(model : Model, tokens : D.List[Int]) : Real !{} =
    let n <- D.length[Int](tokens)
    let length <- length_mass(model, n)
    let emissions <- mixture_mass(model.components, tokens)
    return length * emissions
```

For a long string, a class may assign positive mass to every emission even
when their product underflows. {qvr:ref}`log_probability` sums the token log
probabilities within each class and combines the class contributions by
log-sum-exp. It returns `None` for a string with zero probability, including
one with a token outside the vocabulary.

```qvr
define log_emissions(row : D.List[Real], tokens : D.List[Int], acc : Real) : D.Option[Real] !{} =
    case tokens
        D.Nil =>
            return D.Some(acc)
        D.Cons(token, tail) =>
            let entry <- D.nth[Real](row, token)
            case entry
                D.Some(p) =>
                    if p > 0.0 then
                        log_emissions(row, tail, acc + log(p))
                    else
                        return D.None
                D.None =>
                    return D.None

define add_logs(left : D.Option[Real], right : D.Option[Real]) : D.Option[Real] !{} =
    case (left, right)
        (D.None, _) =>
            return right
        (_, D.None) =>
            return left
        (D.Some(a), D.Some(b)) =>
            return D.Some(max(a, b) + log1p(exp(min(a, b) - max(a, b))))

define mixture_log(components : D.List[Component], tokens : D.List[Int], acc : D.Option[Real]) : D.Option[Real] !{} =
    case components
        D.Nil =>
            return acc
        D.Cons(c, tail) =>
            if c.weight > 0.0 then
                let term <- log_emissions(c.emissions, tokens, log(c.weight))
                let total <- add_logs(acc, term)
                mixture_log(tail, tokens, total)
            else
                mixture_log(tail, tokens, acc)

export define log_probability(model : Model, tokens : D.List[Int]) : D.Option[Real] !{} =
    case tokens
        D.Nil =>
            return D.Some(log(model.stop))
        D.Cons(_, _) =>
            if model.stop == 1.0 then
                return D.None
            else
                let mixture <- mixture_log(model.components, tokens, D.None)
                case mixture
                    D.None =>
                        return D.None
                    D.Some(score) =>
                        let n <- D.length[Int](tokens)
                        return D.Some(log(model.stop) + real(n) * log1p(0.0 - model.stop) + score)
```

## Drawing a string

To sample, pass a computation `uniform(i)` that returns independent
uniform draws in $[0,1)$ at successive integer addresses starting at zero.
We first count the number of unsuccessful stopping trials, then draw a
class once and use that class's emission probabilities at every position.
For a deterministic check, we can substitute a fixed sequence of draws
and inspect the resulting string, as in the [sampling examples](examples/strings.qvr.md).

```qvr
define pick(row : D.List[Real], u : Real, index : Int, last : Int) : Int !{} =
    case row
        D.Nil =>
            return last
        D.Cons(p, tail) =>
            if u < p then
                return index
            else
                pick(tail, u - p, index + 1, select(p > 0.0, index, last))

define class_weights(components : D.List[Component]) : D.List[Real] !{} =
    case components
        D.Nil =>
            return D.Nil
        D.Cons(c, tail) =>
            let rest <- class_weights(tail)
            return D.Cons(c.weight, rest)

define draw_tokens(row : D.List[Real], length : Int, offset : Int, uniform : Int -> Real !{| rho}) : D.Option[D.List[Int]] !{| rho} =
    if length == 0 then
        return D.Some(D.Nil)
    else
        let u <- uniform(offset)
        if u >= 0.0 && u < 1.0 then
            let token <- pick(row, u, 0, -1)
            let rest <- draw_tokens(row, length - 1, offset + 1, uniform)
            case rest
                D.None =>
                    return D.None
                D.Some(tail) =>
                    return D.Some(D.Cons(token, tail))
        else
            return D.None

define draw_length(stop : Real, offset : Int, uniform : Int -> Real !{| rho}) : D.Option[Int] !{| rho} =
    let u <- uniform(offset)
    if u >= 0.0 && u < 1.0 then
        if u < stop then
            return D.Some(offset)
        else
            draw_length(stop, offset + 1, uniform)
    else
        return D.None

export define sample_string(model : Model, uniform : Int -> Real !{| rho}) : D.Option[D.List[Int]] !{| rho} =
    let size <- draw_length(model.stop, 0, uniform)
    case size
        D.None =>
            return D.None
        D.Some(n) =>
            let u <- uniform(n + 1)
            if u >= 0.0 && u < 1.0 then
                let weights <- class_weights(model.components)
                let index <- pick(weights, u, 0, -1)
                let class <- D.nth[Component](model.components, index)
                case class
                    D.None =>
                        return D.None
                    D.Some(c) =>
                        draw_tokens(c.emissions, n, n + 2, uniform)
            else
                return D.None
```

A QVR model can instead draw from its random effect. Each request for the
next uniform occurs in the call frame of the position that needs it, so a
handler can sample a new value at each request.

```qvr
export instance source : Random

define draw_uniform(i : Int) : Real !{source} =
    perform source.sample[Real](site("uniform"), Uniform(low=0.0, high=1.0))

export define draw(model : Model) : D.Option[D.List[Int]] !{source} =
    sample_string(model, draw_uniform)
```
