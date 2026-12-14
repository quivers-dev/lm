# Which hidden structures could have produced this string?

In *they can fish*, *can* may be a modal or a main verb, and *fish* may be
a verb or a noun. A model that generates words from parts of speech
assigns the string the sum of the probabilities of every tag sequence
that can produce it. A model that generates words at the leaves of a tree
also sums over the ways of grouping those words into constituents. The
number of such analyses grows exponentially with the length of the
string, and yet both sums can be computed in polynomial time.

This module computes them for a
[hidden Markov model](https://en.wikipedia.org/wiki/Hidden_Markov_model)
(HMM), by the forward algorithm, and for a binary
[probabilistic context-free grammar](https://en.wikipedia.org/wiki/Probabilistic_context-free_grammar)
(PCFG), by the inside algorithm. Both are instances of one idea:
analyses that share a subproblem are grouped, and the sum over analyses
distributes over the product within each. We first give the two
recursions with explicit rules in QVR, then state when the resulting
distribution on finite strings is normalized, and then describe the
trainable Python models, which fit rule probabilities to unannotated
strings. The [worked examples](examples/structured.qvr.md) check the
recursions against sums over paths and trees written out by hand.

## Stopping a hidden Markov model

An HMM chooses an initial state, emits a token, and then either stops in
that state or moves to another. A separate start-to-stop transition
generates the empty string. Sentence boundaries can bear on the analysis
of the final word: the tagger of [Brants (2000)](https://doi.org/10.3115/974147.974178) includes a
transition from the final part of speech to an end marker when comparing
candidate taggings, though its transitions condition on two preceding
tags where the chain here conditions on one state.

A `Chain` over states $1,\ldots,S$ has an empty-string probability
$\eta$, initial weights $\iota_j$, stopping weights $\sigma_j$,
transition weights $a_{ij}$, and emission weights $e_j(v)$. It is locally
normalized when

$$\eta+\sum_j\iota_j=1,\qquad \sigma_i+\sum_j a_{ij}=1,\qquad \sum_v e_j(v)=1.$$

Each `Boundary` gives the weight of starting or of stopping in a state,
according to the list it belongs to, and rules that share their fields
add. The functions below do not check normalization, so they compute the
same sums for any nonnegative weights.

```qvr
import std.data as D

export record Boundary {state : Int, mass : Real}
export record Move {source : Int, target : Int, mass : Real}
export record Lexical {category : Int, token : Int, mass : Real}
export record Chain {empty : Real, starts : D.List[Boundary], stops : D.List[Boundary], moves : D.List[Move], lexicon : D.List[Lexical]}

define initialize(rows : D.List[Boundary], done : D.FiniteMap[Int, Real]) : D.FiniteMap[Int, Real] !{} =
    case rows
        D.Nil =>
            return done
        D.Cons(row, tail) =>
            let next <- D.map_insert_with[Int, Real](D.ord_int, D.add_real, row.state, row.mass, done)
            initialize(tail, next)

define emit(rows : D.List[Lexical], token : Int, before : D.FiniteMap[Int, Real], done : D.FiniteMap[Int, Real]) : D.FiniteMap[Int, Real] !{} =
    case rows
        D.Nil =>
            return done
        D.Cons(rule, tail) =>
            if rule.token == token then
                let incoming <- D.map_get_or[Int, Real](D.ord_int, rule.category, 0.0, before)
                let updated <- D.map_insert_with[Int, Real](D.ord_int, D.add_real, rule.category, incoming * rule.mass, done)
                emit(tail, token, before, updated)
            else
                emit(tail, token, before, done)

define move(rows : D.List[Move], current : D.FiniteMap[Int, Real], done : D.FiniteMap[Int, Real]) : D.FiniteMap[Int, Real] !{} =
    case rows
        D.Nil =>
            return done
        D.Cons(edge, tail) =>
            let mass <- D.map_get_or[Int, Real](D.ord_int, edge.source, 0.0, current)
            let updated <- D.map_insert_with[Int, Real](D.ord_int, D.add_real, edge.target, mass * edge.mass, done)
            move(tail, current, updated)

define boundary_sum(rows : D.List[Boundary], current : D.FiniteMap[Int, Real]) : Real !{} =
    case rows
        D.Nil =>
            return 0.0
        D.Cons(row, tail) =>
            let mass <- D.map_get_or[Int, Real](D.ord_int, row.state, 0.0, current)
            let rest <- boundary_sum(tail, current)
            return row.mass * mass + rest
```

The *forward weight* $\alpha_t(j)$ is the total weight of all paths that
emit $w_1\cdots w_t$ and are in state $j$ at position $t$. Grouping paths
by their last state gives the recursion

$$\alpha_1(j)=\iota_j\,e_j(w_1),\qquad \alpha_t(j)=e_j(w_t)\sum_{i}\alpha_{t-1}(i)\,a_{ij},$$

and only the paths that take a stopping transition after the last token
contribute to the string:

$$p(w)=\sum_j\alpha_n(j)\,\sigma_j,\qquad p(\varepsilon)=\eta.$$

Each step visits every transition once, so the computation takes time
$O(n\,|a|)$ for a string of length $n$, against the $S^n$ paths it sums
([Eisner, 2016](https://doi.org/10.18653/v1/W16-5901)).

```qvr
define continue_path(model : Chain, tokens : D.List[Int], current : D.FiniteMap[Int, Real]) : Real !{} =
    case tokens
        D.Nil =>
            boundary_sum(model.stops, current)
        D.Cons(token, tail) =>
            let incoming <- move(model.moves, current, D.MapNil)
            let after <- emit(model.lexicon, token, incoming, D.MapNil)
            continue_path(model, tail, after)

export define forward_mass(model : Chain, word : D.List[Int]) : Real !{} =
    case word
        D.Nil =>
            return model.empty
        D.Cons(token, tail) =>
            let incoming <- initialize(model.starts, D.MapNil)
            let after <- emit(model.lexicon, token, incoming, D.MapNil)
            continue_path(model, tail, after)
```

## Summing over parse trees

In a binary PCFG, a category either emits one token or expands to an
ordered pair of categories. The string *old men and women* receives
contributions from a tree in which *old* modifies *men* and from one in
which it modifies the coordination *men and women*. The *inside weight*
$I(A,i,j)$ is the total probability of every subtree rooted in $A$ whose
yield is $w_{i+1}\cdots w_j$ ([Eisner, 2016](https://doi.org/10.18653/v1/W16-5901)).

A `Grammar` has an empty-string probability $\eta$, root weights
$\rho_A$, binary rules $A\to B\,C$ with weights $\theta_{A\to BC}$, and
lexical rules $A\to v$ with weights $\theta_{A\to v}$. The chart is a
finite map from $(i,j,A)$ to $I(A,i,j)$, in which an absent entry is
zero.

```qvr
export record Binary {parent : Int, left : Int, right : Int, mass : Real}
export record Grammar {empty : Real, starts : D.List[Boundary], binary : D.List[Binary], lexicon : D.List[Lexical]}
record Chart {cells : D.FiniteMap[D.List[Int], Real]}

define order_key(x : D.List[Int], y : D.List[Int]) : Int !{} =
    D.List.ord[Int](D.ord_int, x, y)

define key(i : Int, j : Int, category : Int) : D.List[Int] !{} =
    return D.Cons(i, D.Cons(j, D.Cons(category, D.Nil)))

define add_entry(chart : Chart, i : Int, j : Int, category : Int, weight : Real) : Chart !{} =
    let address <- key(i, j, category)
    let cells <- D.map_insert_with[D.List[Int], Real](order_key, D.add_real, address, weight, chart.cells)
    return {cells = cells}

define inside(chart : Chart, i : Int, j : Int, category : Int) : Real !{} =
    let address <- key(i, j, category)
    D.map_get_or[D.List[Int], Real](order_key, address, 0.0, chart.cells)

define scan_token(rules : D.List[Lexical], token : Int, i : Int, chart : Chart) : Chart !{} =
    case rules
        D.Nil =>
            return chart
        D.Cons(rule, rest) =>
            if rule.token == token then
                let updated <- add_entry(chart, i, i + 1, rule.category, rule.mass)
                scan_token(rest, token, i, updated)
            else
                scan_token(rest, token, i, chart)

define leaves(rules : D.List[Lexical], word : D.List[Int], i : Int, chart : Chart) : Chart !{} =
    case word
        D.Nil =>
            return chart
        D.Cons(token, rest) =>
            let updated <- scan_token(rules, token, i, chart)
            leaves(rules, rest, i + 1, updated)
```

A lexical rule contributes to a span of width one. For a wider span, each
split point $k$ and each binary rule contribute the product of the rule
weight and the inside weights of the two children:

$$I(A,i,i+1)=\theta_{A\to w_{i+1}},\qquad I(A,i,j)=\sum_{A\to B\,C}\ \sum_{k=i+1}^{j-1}\theta_{A\to BC}\,I(B,i,k)\,I(C,k,j).$$

The string probability sums the complete spans over root categories:

$$p(w)=\sum_A\rho_A\,I(A,0,n),\qquad p(\varepsilon)=\eta.$$

Computing spans in order of increasing width ensures that both child
weights are final before they are used, even when the parent recurs on
the right-hand side of one of its own rules. With $|R|$ binary rules the
computation takes time $O(n^3|R|)$.

```qvr
define combine(rules : D.List[Binary], i : Int, k : Int, j : Int, chart : Chart) : Chart !{} =
    case rules
        D.Nil =>
            return chart
        D.Cons(rule, rest) =>
            let a <- inside(chart, i, k, rule.left)
            let b <- inside(chart, k, j, rule.right)
            let updated <- add_entry(chart, i, j, rule.parent, rule.mass * a * b)
            combine(rest, i, k, j, updated)

define splits(rules : D.List[Binary], i : Int, k : Int, j : Int, chart : Chart) : Chart !{} =
    if k >= j then
        return chart
    else
        let updated <- combine(rules, i, k, j, chart)
        splits(rules, i, k + 1, j, updated)

define spans(rules : D.List[Binary], n : Int, width : Int, i : Int, chart : Chart) : Chart !{} =
    if width > n then
        return chart
    else
        if i + width > n then
            spans(rules, n, width + 1, 0, chart)
        else
            let updated <- splits(rules, i, i + 1, i + width, chart)
            spans(rules, n, width, i + 1, updated)

define roots(rows : D.List[Boundary], n : Int, chart : Chart) : Real !{} =
    case rows
        D.Nil =>
            return 0.0
        D.Cons(row, rest) =>
            let value <- inside(chart, 0, n, row.state)
            let tail <- roots(rest, n, chart)
            return row.mass * value + tail

export define inside_mass(grammar : Grammar, word : D.List[Int]) : Real !{} =
    case word
        D.Nil =>
            return grammar.empty
        D.Cons(_, _) =>
            let n <- D.length[Int](word)
            let first <- leaves(grammar.lexicon, word, 0, {cells = (D.MapNil : D.FiniteMap[D.List[Int], Real])})
            let chart <- spans(grammar.binary, n, 2, 0, first)
            roots(grammar.starts, n, chart)
```

Both recursions use only sums and products of weights, and so they
remain valid when these are replaced by the operations of any
[semiring](https://quivers.dev/reference/qvr/semirings/). The trainable
models below use the log semiring, in which the product is addition and
the sum is log-sum-exp.

## Keeping the finite-string distribution normalized

Local normalization is necessary for a language model but not sufficient.
For a grammar, the binary and lexical weights of each parent must sum to
one, and the root weights must sum to one with $\eta$. Even then a
derivation can have positive probability of never terminating. A grammar
with the single category $A$ illustrates the problem: if $A$ expands to
two copies of itself with probability $b$ and otherwise emits a terminal,
the total probability $q$ of finite trees is the least solution of
$q=(1-b)+b\,q^2$, which is $(1-b)/b<1$ whenever $b>1/2$
([Chi and Geman, 1998](https://aclanthology.org/J98-2005/)).

The trainable [`ProbabilisticGrammar`](../qvr_lm/structured.py) rules
this out by bounding each category's branching probability by a constant
$c<1/2$. The expected number of nonterminals at depth $d$ of a derivation
is then at most $(2c)^d$, which by Markov's inequality also bounds the
probability that a derivation reaches depth $d$, and this bound tends to
zero. The trainable `HiddenMarkovModel` imposes a lower bound $s>0$ on
the probability of stopping at each step, so that the probability of
continuing for $d$ more steps is at most $(1-s)^d$. Both models are thus
tight for every parameter value the optimizer can reach. The bounds are
sufficient conditions, and they exclude some tight grammars, for
instance one that branches with probability exactly one half.

## Fitting to strings without paths or trees

The trainable models parameterize every local distribution by a softmax
and run the two recursions in log space. Since $\log p_\theta(w)$ is then
a differentiable function of the parameters, both models can be fitted to
an unannotated corpus by gradient ascent on the likelihood with
[`fit_strings`](distribution.qvr.md#fitting-a-user-defined-distribution).
The gradient has a familiar reading: for a rule with log weight
$\lambda_r$,

$$\frac{\partial\log p_\theta(w)}{\partial\lambda_r}=\mathbb{E}\bigl[\,\#r\mid w\,\bigr],$$

the expected number of uses of $r$ among the analyses of $w$ under the
posterior. Backpropagation through the forward or inside recursion thus
computes the same expectations as the forward-backward and inside-outside
algorithms ([Eisner, 2016](https://doi.org/10.18653/v1/W16-5901)).

```python
from copy import deepcopy

from qvr_lm.distributions import fit_strings, fit_preferences, Preference
from qvr_lm.structured import HiddenMarkovModel, ProbabilisticGrammar

models = (HiddenMarkovModel(2, 3), ProbabilisticGrammar(2, 3))
for model in models:
    fit_strings(model, [[(), (0, 1)]] * 4, learning_rate=0.02)
```

We may instead wish to update only the emission probabilities, holding
the transition and branching probabilities fixed. An
[expectation-maximization](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm)
(EM) update ([Dempster et al., 1977](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)) uses the expected
number of times $\bar c(j,v)$ that each state or category $j$ emitted
each token $v$. For the HMM, these are sums of the posterior state
probabilities $\gamma_t(j)\propto\alpha_t(j)\,\beta_t(j)$ over the
positions where $v$ occurs. For the PCFG, they are the gradient above
with respect to the log weights of the lexical rules. Normalizing each
occupied row,

$$\hat e_j(v)=\frac{\bar c(j,v)}{\sum_{v'}\bar c(j,v')},$$

maximizes the expected complete-data log likelihood, the reestimation
that [Chi and Geman (1998)](https://aclanthology.org/J98-2005/) show always yields a tight grammar
when applied to all the rules of a nonterminal.

The function `lexical_em_step` moves each occupied row a fraction
$\rho\in(0,1)$ of the way to this maximum,

$$e_j^{\mathrm{new}}=(1-\rho)\,e_j+\rho\,\hat e_j,$$

and returns the expected counts. Such a partial update is a *generalized*
EM step. The expected complete-data log likelihood is concave in $e_j$,
so it cannot decrease along the segment toward its maximizer, and a token
absent from a batch retains positive probability in every row that
previously gave it some.

```python
from qvr_lm.structured import lexical_em_step

for model in models:
    expected_counts = lexical_em_step(model, [(0, 1), (0, 0)], rate=0.5)
```

If a speaker judges *ab* preferable to *ba*, we can record the judgment
as a pair of token sequences and train on their relative probabilities.
Copying the fitted model fixes the reference probabilities while the
[preference trainer](distribution.qvr.md#fitting-a-user-defined-distribution)
updates the model.

```python
for model in models:
    reference = deepcopy(model)
    judgments = [Preference(chosen=(0, 1), rejected=(1, 0))]
    fit_preferences(model, reference, [judgments] * 4, learning_rate=0.02)
```

For an observed string, `state_posterior` returns the HMM posteriors
$\gamma_t(j)$ at each position, conditioned on the entire string and on
its end. The grammar's `root_posterior` returns the posterior over the
root category of a nonempty yield, proportional to $\rho_A\,I(A,0,n)$. A
call to `sample` draws a complete string from either model, the empty
string included.

```python
import torch

chain, grammar = models
tags = chain.state_posterior((0, 1))     # two positions by three states
roots = grammar.root_posterior((0, 1))   # three root categories
draws = torch.Generator().manual_seed(5)
words = [model.sample(generator=draws) for model in models]
```

The [exact examples](examples/structured.qvr.md) compare hidden paths
with different stopping probabilities and sum the two parses of a
three-token string. The [string models](strings.qvr.md) are the special
case in which the latent structure is a single class, and the
[estimation module](estimation.qvr.md) treats latent structures too
numerous to sum.

## References

- Brants, T. (2000). TnT: A statistical part-of-speech tagger. In *Proceedings of the Sixth Conference on Applied Natural Language Processing*, 224–231. [doi:10.3115/974147.974178](https://doi.org/10.3115/974147.974178)
- Chi, Z., & Geman, S. (1998). Estimation of probabilistic context-free grammars. *Computational Linguistics*, 24(2), 299–305. [aclanthology.org/J98-2005](https://aclanthology.org/J98-2005/)
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B (Methodological)*, 39(1), 1–22. [doi:10.1111/j.2517-6161.1977.tb01600.x](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)
- Eisner, J. (2016). Inside-outside and forward-backward algorithms are just backprop (tutorial paper). In *Proceedings of the Workshop on Structured Prediction for NLP*, 1–17. [doi:10.18653/v1/W16-5901](https://doi.org/10.18653/v1/W16-5901)
