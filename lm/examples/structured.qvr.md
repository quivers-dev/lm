# What changes when two hidden analyses have the same yield?

## Two paths through a chain

Consider two states that emit the same token, *a*. The chain stops before
entering either state with probability $1/5$. Each state has starting
weight $2/5$, but state 0 stops after an emission with probability $1/4$,
and state 1 with probability $3/4$. Every move switches states.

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
$(2/5)(3/4)(3/4)=9/40$. Going the other way contributes only
$(2/5)(1/4)(1/4)=1/40$. Keeping both analyses gives probability $1/4$
to observing *aa* and then stopping.

```qvr
test "the forward sum includes the less probable path" =
    expect chain_mass(D.Cons(0, D.Cons(0, D.Nil))) == 1/4 exactly
    expect chain_mass(D.Cons(0, D.Cons(0, D.Cons(0, D.Nil)))) == 3/40 exactly
```

## Two trees from a recursive rule

Let $A$ branch to $A\ A$ with probability $1/4$ and emit *a* otherwise.
The start symbol derives the empty string with probability $1/5$ and
chooses $A$ with probability $4/5$. There is one way to group two tokens.
Three tokens admit both $((a\ a)\ a)$ and $(a\ (a\ a))$. Each tree uses
two binary and three lexical rules, giving it probability
$(4/5)(1/4)^2(3/4)^3=27/1280$.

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

Changing the two children to distinct categories also distinguishes their
order. If only the left child emits *a* and only the right child emits *b*,
the root assigns its entire probability to *ab*.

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
