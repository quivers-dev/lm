# What changes when two hidden analyses have the same yield?

A string's probability under a [hidden Markov model or a probabilistic
grammar](../structured.qvr.md) is a sum over the analyses that yield it.
When a string has one analysis, the forward and inside recursions reduce
to a product, and an error in how they combine alternatives would go
unnoticed. This example uses strings with exactly two analyses, whose
probabilities can be written out by hand, first for a chain and then for
a grammar.

## Two paths through a chain

Consider two states that emit the same token, *a*. The chain stops
before entering either state with probability $\eta=1/5$. Each state has
initial weight $\iota=2/5$, but state 0 stops after an emission with
probability $\sigma_0=1/4$ and state 1 with probability $\sigma_1=3/4$.
Every move switches states. For a single *a*,

$$p(a)=\iota_0\sigma_0+\iota_1\sigma_1=\tfrac{2}{5}\cdot\tfrac{1}{4}+\tfrac{2}{5}\cdot\tfrac{3}{4}=\tfrac{2}{5}.$$

```qvr
import std.data as D
import lm.structured as S

define boundary(state : Int, mass : Real) : S.Boundary !{} =
    return {state = state, mass = mass}

define move(source : Int, target : Int, mass : Real) : S.Move !{} =
    return {source = source, target = target, mass = mass}

define lexical(category : Int, token : Int, mass : Real) : S.Lexical !{} =
    return {category = category, token = token, mass = mass}

define binary(parent : Int, left : Int, right : Int, mass : Real) : S.Binary !{} =
    return {parent = parent, left = left, right = right, mass = mass}

define alternating() : S.Chain !{} =
    let start0 <- boundary(0, 0.4)
    let start1 <- boundary(1, 0.4)
    let stop0 <- boundary(0, 0.25)
    let stop1 <- boundary(1, 0.75)
    let switch0 <- move(0, 1, 0.75)
    let switch1 <- move(1, 0, 0.25)
    let a0 <- lexical(0, 0, 1.0)
    let a1 <- lexical(1, 0, 1.0)
    return {empty = 0.2, starts = D.Cons(start0, D.Cons(start1, D.Nil)), stops = D.Cons(stop0, D.Cons(stop1, D.Nil)), moves = D.Cons(switch0, D.Cons(switch1, D.Nil)), lexicon = D.Cons(a0, D.Cons(a1, D.Nil))}

define chain_mass(word : D.List[Int]) : Real !{} =
    let model <- alternating()
    S.forward_mass(model, word)

test "the empty path and the two one-token paths have distinct stopping events" =
    expect chain_mass(D.Nil) == 1/5 exactly
    expect chain_mass(D.Cons(0, D.Nil)) == 2/5 exactly
    expect chain_mass(D.Cons(1, D.Nil)) == 0.0 exactly
```

For *aa*, the path from state 0 to state 1 contributes
$\tfrac{2}{5}\cdot\tfrac{3}{4}\cdot\tfrac{3}{4}=\tfrac{9}{40}$, and the
path in the other direction contributes only
$\tfrac{2}{5}\cdot\tfrac{1}{4}\cdot\tfrac{1}{4}=\tfrac{1}{40}$. The
[forward sum](../structured.qvr.md#stopping-a-hidden-markov-model) keeps
both, giving $1/4$. A procedure that kept only the more probable path
would report $9/40$.

```qvr
test "the forward sum includes the less probable path" =
    expect chain_mass(D.Cons(0, D.Cons(0, D.Nil))) == 1/4 exactly
    expect chain_mass(D.Cons(0, D.Cons(0, D.Cons(0, D.Nil)))) == 3/40 exactly
```

## Two trees from a recursive rule

Let $A\to A\,A$ have probability $1/4$ and $A\to a$ probability $3/4$.
The start symbol derives the empty string with probability $1/5$ and
chooses $A$ with probability $4/5$. Two tokens can be grouped in one
way. Three tokens admit both $((a\,a)\,a)$ and $(a\,(a\,a))$, and each
tree uses two binary and three lexical rules:

$$p(\text{one tree})=\tfrac{4}{5}\bigl(\tfrac{1}{4}\bigr)^{2}\bigl(\tfrac{3}{4}\bigr)^{3}=\tfrac{27}{1280},\qquad p(aaa)=2\cdot\tfrac{27}{1280}=\tfrac{27}{640}.$$

The [inside recursion](../structured.qvr.md#summing-over-parse-trees)
finds the two trees as the two split points of the widest span. The
branching probability here is below one half, so this grammar is tight.

```qvr
define tree_mass(word : D.List[Int]) : Real !{} =
    let start <- boundary(0, 0.8)
    let branch <- binary(0, 0, 0, 0.25)
    let a <- lexical(0, 0, 0.75)
    let model : S.Grammar = {empty = 0.2, starts = D.Cons(start, D.Nil), binary = D.Cons(branch, D.Nil), lexicon = D.Cons(a, D.Nil)}
    S.inside_mass(model, word)

test "the lexical and empty rules determine the one-token and empty yields" =
    expect tree_mass(D.Nil) == 1/5 exactly
    expect tree_mass(D.Cons(0, D.Nil)) == 3/5 exactly
    expect tree_mass(D.Cons(1, D.Nil)) == 0.0 exactly

test "both bracketings contribute to the three-token string" =
    expect tree_mass(D.Cons(0, D.Cons(0, D.Nil))) == 9/80 exactly
    expect tree_mass(D.Cons(0, D.Cons(0, D.Cons(0, D.Nil)))) == 27/640 exactly
```

Giving the two children distinct categories also distinguishes their
order. If only the left child emits *a* and only the right child emits
*b*, the root assigns its entire probability to *ab* and none to *ba*.

```qvr
define ordered(word : D.List[Int]) : Real !{} =
    let root <- boundary(0, 1.0)
    let branch <- binary(0, 1, 2, 1.0)
    let a <- lexical(1, 0, 1.0)
    let b <- lexical(2, 1, 1.0)
    let model : S.Grammar = {empty = 0.0, starts = D.Cons(root, D.Nil), binary = D.Cons(branch, D.Nil), lexicon = D.Cons(a, D.Cons(b, D.Nil))}
    S.inside_mass(model, word)

test "the left and right children generate disjoint portions of the yield" =
    expect ordered(D.Cons(0, D.Cons(1, D.Nil))) == 1.0 exactly
    expect ordered(D.Cons(1, D.Cons(0, D.Nil))) == 0.0 exactly
    expect ordered(D.Cons(0, D.Nil)) == 0.0 exactly
```

The same construction underlies the
[Python checks](../../checks/test_structured.py), which compare the
trainable models' posteriors and gradients with explicit enumeration.
