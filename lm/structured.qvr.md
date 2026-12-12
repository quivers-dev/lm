# Which hidden structures could have produced this string?

In *they can fish*, *can* may be a modal or a main verb and *fish* may be a
verb or a noun. A model that generates words from parts of speech assigns the
string the sum of the probabilities of the tag sequences that can produce it.
A model that generates words at the leaves of a tree also sums over ways of
grouping those words into constituents. We can compute both sums without
enumerating the hidden structures.

The forward algorithm groups paths by their last state. The inside algorithm
groups subtrees by their root and by the portion of the string they generate.
We first compute these quantities with explicit rules in QVR, then fit rule
probabilities from unannotated strings in Python.

## Stopping a hidden Markov model

A hidden Markov model (HMM) chooses an initial state, emits a token, then
either stops in that state or moves to another. A separate start-to-stop
transition generates the empty string. Sentence boundaries can also bear on
the analysis of the final word. Brants’s tagger includes a transition from
the final part of speech to the end marker when comparing candidate taggings.
Its tag transitions depend on the preceding two tags, while the transitions
here depend on one state. [Brants (2000, §2.1)](https://aclanthology.org/A00-1031/)

Each `Boundary` gives the probability of starting or stopping in a particular
state, depending on which list it belongs to. Initial weights include the
probability of beginning a nonempty string, and the moves out of a state
share their unit of probability with its stop. The emission probabilities
sum to one within each state.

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

After the first emission, the forward weight of state $j$ is the product
of its initial weight and its probability of emitting that token. At each
later position, we collect the mass arriving along every edge into $j$,
then multiply by the emission probability in $j$. After the last token,
only paths that also take a stopping transition contribute to the word.
[Eisner (2016, §8.1 and Appendix B)](https://aclanthology.org/W16-5901/)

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

In a binary probabilistic context-free grammar (PCFG), a category either
emits one token or expands to an ordered pair of categories. The probability
of the string *old men and women*, for instance, can receive contributions
from a tree in which *old* modifies *men* and another in which it modifies
the coordination *men and women*. The inside weight $I(A,i,j)$ sums
the probability of every subtree rooted at $A$ whose yield occupies
positions $i$ through $j-1$. [Eisner (2016, §§2–3)](https://aclanthology.org/W16-5901/)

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
split $k$ and each rule $A\rightarrow B\ C$ contribute the product of the
rule probability, $I(B,i,k)$, and $I(C,k,j)$. Computing the spans in order
of increasing width ensures that both child weights are available even when
the parent recurs on the right-hand side of a rule.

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

## Keeping the finite-string distribution normalized

For an explicit QVR grammar, the sum of the binary and lexical probabilities
must be one for each parent, and the initial weights must sum to one with
the empty-string probability. Even when these conditions hold, a derivation
can have positive probability of continuing forever. A grammar with the
single category $A$ illustrates the problem. If $A$ expands to two copies
of itself with probability $b>1/2$ and otherwise emits a terminal, the
total probability of finite trees is $(1-b)/b$.
[Chi and Geman (1998, §1)](https://aclanthology.org/J98-2005/)

The [trainable grammar](../qvr_lm/structured.py) sets an upper bound
$c<1/2$ on each category’s branching probability. The expected number
of nonterminals at depth $d$ is thus at most $(2c)^d$, which also bounds
the probability that a derivation reaches that depth. This bound tends
to zero. The trainable HMM imposes a positive lower bound $s$ on the
probability of stopping at each step, so the probability of continuing
for $d$ more steps is at most $(1-s)^d$.

## Fitting to strings without paths or trees

The trainable models use log probabilities, so multiplying small rule
probabilities becomes addition and summing alternatives becomes a
log-sum-exp operation. A derivation's contribution to the gradient of the
log probability is weighted by its posterior probability given the string.
We can thus fit either model to an unannotated corpus, retaining uncertainty
about the hidden structure at every step. [Eisner (2016, §§4–5)](https://aclanthology.org/W16-5901/)

```python
from copy import deepcopy

from qvr_lm.distributions import fit_strings, fit_preferences, Preference
from qvr_lm.structured import HiddenMarkovModel, ProbabilisticGrammar

models = (HiddenMarkovModel(2, 3), ProbabilisticGrammar(2, 3))
for model in models:
    fit_strings(model, [[(), (0, 1)]] * 4, learning_rate=0.02)
```

We may instead wish to update only the probabilities of emitting *a* and
*b*, holding the transition and branching probabilities fixed. An
expectation-maximization (EM) update uses the expected number of times each
state or category emitted each token. For the HMM, we add the posterior state
probabilities at the positions where that token occurs. For the PCFG, we
differentiate the log inside sum with respect to the log weight of each
lexical rule, treating these weights as independent variables.
[Eisner (2016, §§4–5)](https://aclanthology.org/W16-5901/)

Normalizing each occupied row of expected counts gives the emission
probabilities that maximize its expected complete-data log likelihood.
Chi and Geman use this reestimation for the full set of rules expanding a
given nonterminal. [Chi and Geman (1998, §2.1)](https://aclanthology.org/J98-2005/)

The function `lexical_em_step` moves the emission probabilities a fraction
of the way to this maximum. Such a partial update is a *generalized EM
step*. Concavity of the expected log likelihood in the emission probabilities
ensures that it cannot decrease along this update, and tokens absent from
a batch retain some probability in every row that previously assigned them
positive mass.

```python
from qvr_lm.structured import lexical_em_step

for model in models:
    expected_counts = lexical_em_step(model, [(0, 1), (0, 0)], rate=0.5)
```

If a speaker judges *ab* preferable to *ba*, we can record the judgment
as a pair of token sequences and train on their relative probabilities.
Copying the fitted model fixes the reference probabilities while the
preference trainer updates the model. [Training on whole strings](distribution.qvr.md)

```python
for model in models:
    reference = deepcopy(model)
    judgments = [Preference(chosen=(0, 1), rejected=(1, 0))]
    fit_preferences(model, reference, [judgments] * 4, learning_rate=0.02)
```

For an observed string, `state_posterior` gives the HMM state probabilities
at each position after conditioning on the entire string and its end.
The grammar’s `root_posterior` gives the category probabilities at the root
of a nonempty yield. A call to `sample` draws a complete string from either
model, including the possibility of drawing the empty string.

```python
import torch

chain, grammar = models
tags = chain.state_posterior((0, 1))     # two positions by three states
roots = grammar.root_posterior((0, 1))   # three root categories
draws = torch.Generator().manual_seed(5)
words = [model.sample(generator=draws) for model in models]
```

The [exact examples](examples/structured.qvr.md) compare hidden paths with
different stopping probabilities and sum two parses of the same three-token
string.

## References

Brants, Thorsten. 2000. TnT – A Statistical Part-of-Speech Tagger. In
*Sixth Applied Natural Language Processing Conference*, pp. 224–231.
[ACL Anthology](https://aclanthology.org/A00-1031/)

Chi, Zhiyi and Stuart Geman. 1998. Estimation of Probabilistic Context-Free
Grammars. *Computational Linguistics* 24(2), 299–305.
[ACL Anthology](https://aclanthology.org/J98-2005/)

Eisner, Jason. 2016. Inside-Outside and Forward-Backward Algorithms Are Just
Backprop (tutorial paper). In *Proceedings of the Workshop on Structured
Prediction for NLP*, pp. 1–17. [ACL Anthology](https://aclanthology.org/W16-5901/)
