# What does a shared class predict about a two-token string?

A [latent-class string model](../strings.qvr.md) draws one class for a
whole string. The consequence is easiest to see by comparison with a
model that draws a class at each position: the two agree on the
distribution of every single token and disagree about pairs. This
example works out that difference, then the conditions a parameter
setting must meet, a string that two classes can both generate, and the
replay of a fixed sequence of uniform draws.

## One class for every token

Let class 0 emit only *a* and class 1 only *b*, with three times as much
weight on class 1 as on class 0, so that $\pi=(1/4,3/4)$, and let the
stopping probability be $s=1/2$. Given length two, either position is
*a* with probability $1/4$. Under the shared class the two positions are
perfectly dependent, so

$$p(aa\mid L=2)=\tfrac{1}{4},\qquad p(aa)=s(1-s)^2\cdot\tfrac{1}{4}=\tfrac{1}{32},\qquad p(ab)=0.$$

Drawing a fresh class at the second position would instead give
$p(aa\mid L=2)=1/16$ and a positive probability to *ab*. A token outside
the vocabulary has probability zero under every class.

Summing the string probabilities over $\Sigma^n$ at each length recovers
the length distribution $s(1-s)^n$, here $1/2,1/4,1/8,\ldots$, and
$s=1$ puts all the mass on the empty string.

```qvr
import std.data as D
import lm.strings as S

define weights() : D.List[Real] !{} =
    return D.Cons(1.0, D.Cons(3.0, D.Nil))

define rows() : D.List[D.List[Real]] !{} =
    let a = D.Cons(1.0, D.Cons(0.0, D.Nil))
    let b = D.Cons(0.0, D.Cons(1.0, D.Nil))
    return D.Cons(a, D.Cons(b, D.Nil))

define binary(stop : Real) : D.Option[S.Model] !{} =
    let w <- weights()
    let r <- rows()
    S.make(stop, w, r)

define mass(stop : Real, word : D.List[Int]) : Real !{} =
    let fitted <- binary(stop)
    case fitted
        D.None =>
            return -1.0
        D.Some(model) =>
            S.probability(model, word)

define lengths(stop : Real, n : Int) : Real !{} =
    let fitted <- binary(stop)
    case fitted
        D.None =>
            return -1.0
        D.Some(model) =>
            S.length_mass(model, n)

define binary_total(prefix : D.List[Int], remaining : Int) : Real !{} =
    if remaining == 0 then
        mass(0.5, prefix)
    else
        let a <- binary_total(D.Cons(0, prefix), remaining - 1)
        let b <- binary_total(D.Cons(1, prefix), remaining - 1)
        return a + b

test "one class is responsible for every token in a string" =
    expect mass(0.5, D.Cons(0, D.Cons(0, D.Nil))) == 1/32 exactly
    expect mass(0.5, D.Cons(1, D.Cons(1, D.Nil))) == 3/32 exactly
    expect mass(0.5, D.Cons(0, D.Cons(1, D.Nil))) == 0.0 exactly
    expect mass(0.5, D.Cons(2, D.Nil)) == 0.0 exactly
    expect mass(0.5, D.Cons(-1, D.Nil)) == 0.0 exactly

test "summing the vocabulary at each length recovers the length marginal" =
    expect binary_total(D.Nil, 0) == 1/2 exactly
    expect binary_total(D.Nil, 1) == 1/4 exactly
    expect binary_total(D.Nil, 2) == 1/8 exactly
    expect binary_total(D.Nil, 3) == 1/16 exactly
    expect lengths(0.5, 4) == 1/32 exactly
    expect lengths(0.5, -1) == 0.0 exactly

test "certain stopping puts all mass on the empty string" =
    expect mass(1.0, D.Nil) == 1.0 exactly
    expect mass(1.0, D.Cons(0, D.Nil)) == 0.0 exactly
```

## Which parameters define a distribution?

A class may have weight zero, and a token may have probability zero
within a class. But the weights must be nonnegative with a positive
total, the stopping probability must lie in $(0,1]$, and all emission
rows must be distributions over the same nonempty vocabulary. Each
violation below makes {qvr:ref}`S.make` return `D.None`.

```qvr
define valid(stop : Real, w : D.List[Real], r : D.List[D.List[Real]]) : Bool !{} =
    let built <- S.make(stop, w, r)
    case built
        D.None =>
            return false
        D.Some(_) =>
            return true

test "mixture weights and emission rows agree" =
    expect valid(0.5, D.Cons(0.0, D.Cons(3.0, D.Nil)), rows())
    expect not valid(0.0, weights(), rows())
    expect not valid(1.1, weights(), rows())
    expect not valid(0.5, D.Nil, D.Nil)
    expect not valid(0.5, D.Cons(0.0, D.Cons(0.0, D.Nil)), rows())
    expect not valid(0.5, D.Cons(-1.0, D.Cons(3.0, D.Nil)), rows())
    expect not valid(0.5, D.Cons(1.0, D.Nil), rows())
    expect not valid(0.5, D.Cons(1.0, D.Nil), D.Cons(D.Nil, D.Nil))
    expect not valid(0.5, weights(), D.Cons(D.Cons(1.0, D.Nil), D.Cons(D.Cons(0.5, D.Cons(0.5, D.Nil)), D.Nil)))
    expect not valid(0.5, D.Cons(1.0, D.Nil), D.Cons(D.Cons(0.7, D.Nil), D.Nil))
    expect not valid(0.5, D.Cons(1.0, D.Nil), D.Cons(D.Cons(-0.1, D.Cons(1.1, D.Nil)), D.Nil))
```

## A string on which two classes agree

If class 0 assigns *a* probability $4/5$ and class 1 assigns it $2/5$,
both classes can produce *ab*, and its probability sums the two
contributions:

$$p(ab)=\tfrac{1}{8}\Bigl(\tfrac{1}{4}\cdot\tfrac{4}{5}\cdot\tfrac{1}{5}+\tfrac{3}{4}\cdot\tfrac{2}{5}\cdot\tfrac{3}{5}\Bigr)=\tfrac{1}{8}\cdot\tfrac{22}{100}=\tfrac{11}{400}.$$

For a string long enough that a class product underflows, the same sum
computed in log space remains finite, and a string of probability zero
has no log probability.

```qvr
define log_value(r : D.List[D.List[Real]], w : D.List[Real], tokens : D.List[Int]) : D.Option[Real] !{} =
    let fit <- S.make(0.5, w, r)
    case fit
        D.None =>
            return D.None
        D.Some(model) =>
            S.log_probability(model, tokens)

define both_paths() : Real !{} =
    let first = D.Cons(0.8, D.Cons(0.2, D.Nil))
    let second = D.Cons(0.4, D.Cons(0.6, D.Nil))
    let w <- weights()
    let score <- log_value(D.Cons(first, D.Cons(second, D.Nil)), w, D.Cons(0, D.Cons(1, D.Nil)))
    case score
        D.Some(value) =>
            return exp(value)
        D.None =>
            return -1.0

define rare_log() : Real !{} =
    let rare = D.Cons(1e-100, D.Cons(1.0, D.Nil))
    let tokens <- D.replicate[Int](4, 0)
    let score <- log_value(D.Cons(rare, D.Nil), D.Cons(1.0, D.Nil), tokens)
    case score
        D.Some(value) =>
            return value
        D.None =>
            return 1.0

test "class log probabilities combine even when a product underflows" [numbers=float64] =
    expect both_paths() == 11/400 within 1e-12
    expect rare_log() == -924.499773100418 within 1e-10
    expect log_value(rows(), weights(), D.Cons(0, D.Cons(1, D.Nil))) == D.None
```

## Replaying uniforms

[Sampling](../strings.qvr.md#drawing-a-string) reads uniform draws at
addressed positions. With $s=1/2$, draws of $3/4$ and $1/2$ continue the
string, and a draw of zero ends it at length two. A class draw of $1/4$
lies at the left endpoint of the interval $[1/4,1)$ of class 1. Both
token draws must then select *b*, the only token that class emits.

```qvr
define fixed(i : Int) : Real !{} =
    if i == 0 then
        return 0.75
    else
        if i == 1 then
            return 0.5
        else
            if i == 3 then
                return 0.25
            else
                return 0.0

define invalid(i : Int) : Real !{} =
    return select(i == 1, 1.0, 0.0)

define draw(stop : Real, uniform : Int -> Real !{}) : D.Option[D.List[Int]] !{} =
    let fit <- binary(stop)
    case fit
        D.None =>
            return D.None
        D.Some(model) =>
            S.sample_string(model, uniform)

test "stopping, choosing a class, and choosing tokens use distinct draws" =
    expect draw(0.5, fixed) == D.Some(D.Cons(1, D.Cons(1, D.Nil)))
    expect draw(1.0, fixed) == D.Some(D.Nil)
    expect draw(1.0, invalid) == D.None
```

To draw a string of unknown length with the same two classes, we can
interpret {qvr:ref}`S.source` with the core provider's
[random handler](https://quivers.dev/reference/qvr/effects-and-handlers/).

```qvr
handler generate for Random : D.Option[D.List[Int]] -> D.Option[D.List[Int]] [coverage=total, implementation=foreign]
    sample resumes 1

export define generate_word(stop : Real) : D.Option[D.List[Int]] !{} =
    let fit <- binary(stop)
    case fit
        D.None =>
            return D.None
        D.Some(model) =>
            handle S.source with generate in
                S.draw(model)
```

Save the following configuration as `runtime.json` and run the command
from the package directory. With seed zero on CPU under the checked
runtime, the result contains three tokens with ID 1, the string *bbb*.

```json
{"providers":[{"name":"core","options":{"handlers":{"generate":{"kind":"draw"}}}}]}
```

```sh
qvr run lm/examples/strings.qvr.md generate_word 0.35 --runtime runtime.json --seed 0
```

The [structured examples](structured.qvr.md) repeat the exercise for
models whose latent variable is a path or a tree.
