# Dependence among tokens without predicting them in order

Consider strings of length at least two, each containing only *a* or only
*b*. Once we know which kind of string we have, its first token gives us
no further information about its second. If we do not know the kind,
observing the first token identifies the second. The tokens are thus
dependent, though no token need be generated from the ones before it.

We capture this dependence with a *latent-class string model*, a
[mixture](https://en.wikipedia.org/wiki/Mixture_model) in which one class
is drawn for the whole string. Its string probability is a finite sum
over classes, so the model is normalized exactly and requires no
left-to-right factorization. This module defines the model, validates its
parameters, computes string probabilities in ordinary and log space, and
samples from it. The [worked examples](examples/strings.qvr.md) check each
operation against values computed by hand.

## The model

Let $V$ be the vocabulary size and $K$ the number of classes. The
parameters are a stopping probability $s\in(0,1]$, class weights
$\pi\in\Delta^{K-1}$, and for each class $k$ an emission distribution
$e_k\in\Delta^{V-1}$. A string is generated in three independent steps:

1. Draw a length $L$ from the
   [geometric distribution](https://en.wikipedia.org/wiki/Geometric_distribution)
   $P(L=n)=s(1-s)^n$ on $n\geq 0$.
2. Draw a class $k$ with probability $\pi_k$.
3. Draw each of the $L$ tokens independently from $e_k$.

The probability of $w=w_1\cdots w_n$ is thus

$$p(w)=s(1-s)^{n}\sum_{k=1}^{K}\pi_k\prod_{t=1}^{n}e_k(w_t).$$

[Gu et al. (2018)](https://doi.org/10.48550/arXiv.1711.02281) use related conditional independence
assumptions for translation: they predict how many target positions each
source token accounts for and then condition every target position on
that shared assignment. Here the latent structure is only a class, and so
the sum over its values is cheap enough to compute exactly, even when two
classes could both have generated the string.

The function {qvr:ref}`make` accepts nonnegative relative class weights with
positive total and normalizes them, dividing first by the largest weight
so that the sum cannot overflow. Token IDs index each emission row from
zero. Every row must have the same positive width, contain probabilities,
and sum to one within $10^{-6}$, after which it is divided by its sum. A
rounded row thus receives the same treatment when we score a string as
when we draw one. {qvr:ref}`make` returns `D.None` for parameters that violate any
of these conditions.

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

## From length to string probability

The model is a language model for every admissible parameter setting. At a
fixed length $n$, each class's product distribution sums to one over
$\Sigma^n$, so

$$\sum_{w\in\Sigma^n}p(w)=s(1-s)^n\sum_k\pi_k=s(1-s)^n,$$

and summing the geometric series over $n\geq 0$ gives one. In particular,
the empty string has probability $s$ regardless of how the classes
distribute their mass over tokens, and the expected length is $(1-s)/s$.

The function {qvr:ref}`length_mass` evaluates $s(1-s)^n$ by repeated squaring, and
{qvr:ref}`probability` multiplies it by the mixture of the class products. A token
outside the vocabulary has probability zero under every class.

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

For a long string, a class may assign positive probability to every token
even when the product underflows. The function {qvr:ref}`log_probability` instead
computes

$$\log p(w)=\log s+n\log(1-s)+\log\sum_{k}\exp\Bigl(\log\pi_k+\sum_{t=1}^{n}\log e_k(w_t)\Bigr),$$

combining the class terms by the same stable log-sum-exp as
[`lm.distribution.log_add`](distribution.qvr.md). It returns `D.None` for a
string with probability zero: one that contains a token outside the
vocabulary, one to which every positively weighted class assigns a zero
emission, or a nonempty string when $s=1$.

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

Sampling follows the generative steps by
[inverse transform](https://en.wikipedia.org/wiki/Inverse_transform_sampling).
The caller passes a computation `uniform(i)` that returns independent
uniform draws in $[0,1)$ at successive integer addresses starting at
zero. Addresses $0,\ldots,n$ are stopping trials: the length is the
number $n$ of trials with $u\geq s$ before the first with $u<s$. Address
$n+1$ selects the class, and addresses $n+2,\ldots,2n+1$ select the
tokens. A categorical draw returns the first index whose cumulative
probability exceeds $u$, and when rounding leaves the cumulative sum just
short of $u$, the last index with positive probability.

Because the uniforms are addressed, a deterministic sequence can be
replayed and the resulting string inspected, as in the
[sampling examples](examples/strings.qvr.md). A draw outside $[0,1)$
yields `D.None`.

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

A QVR model can instead draw from its
[random effect](https://quivers.dev/reference/qvr/effects-and-handlers/).
Each request for the next uniform occurs in the call frame of the
position that needs it, so a handler can sample a fresh value at each
request.

```qvr
export instance source : Random

define draw_uniform(i : Int) : Real !{source} =
    perform source.sample[Real](site("uniform"), Uniform(low=0.0, high=1.0))

export define draw(model : Model) : D.Option[D.List[Int]] !{source} =
    sample_string(model, draw_uniform)
```

The latent class is the simplest structure that makes tokens dependent
without ordering them. The [structured models](structured.qvr.md) replace
it with a state path or a parse tree and replace the sum over classes with
the forward or inside recursion, and the
[diffusion model](diffusion.qvr.md) replaces the geometric length law with
a learned categorical one.

## References

- Gu, J., Bradbury, J., Xiong, C., Li, V. O. K., & Socher, R. (2018). Non-autoregressive neural machine translation. In *6th International Conference on Learning Representations*. [doi:10.48550/arXiv.1711.02281](https://doi.org/10.48550/arXiv.1711.02281)
