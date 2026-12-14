# Conditioning a string model on a finite event

The operations of the [distribution module](../distribution.qvr.md)
require only a function that returns the log probability of a candidate
string. This example supplies such a function for a lexicon of three
strings, small enough that conditioning and corpus likelihood can be
checked by hand, and then fits a trainable model over the same strings in
Python.

## A three-string lexicon

Let the lexicon $p$ assign probability $1/4$ to *sleep*, $1/2$ to
*slept*, $1/4$ to the empty string, and zero to everything else. For a
finite event $A$,

$$p(x\mid A)=\frac{p(x)\,[x\in A]}{\sum_{y\in A}p(y)}.$$

An event is a set, so listing *slept* twice among the alternatives does
not count it twice, and

$$p(\textit{slept}\mid\{\textit{sleep},\textit{slept}\})=\frac{1/2}{1/4+1/2}=\frac{2}{3}.$$

A string outside the event has conditional probability zero, even when
its unconditional probability is positive, and conditioning on the empty
event is undefined.

A corpus is a list and keeps its repetitions. Two observations of
*slept* have joint probability $(1/2)^2=1/4$, a corpus that contains the
impossible string *wake* has no log probability, and the empty corpus
has log probability zero.

```qvr
import std.data as D
import lm.distribution as M

define lexicon(word : String) : D.Option[Real] !{} =
    if word == "sleep" then
        return D.Some(log(0.25))
    else
        if word == "slept" then
            return D.Some(log(0.5))
        else
            if word == "" then
                return D.Some(log(0.25))
            else
                return D.None

define alternatives() : D.Set[String] !{} =
    D.set_from_list[String](D.ord_string, D.Cons("sleep", D.Cons("slept", D.Cons("slept", D.Nil))))

export define past() : D.Option[Real] !{} =
    let words <- alternatives()
    M.conditional[String](lexicon, D.ord_string, "slept", words)

define joint() : Real !{} =
    let score <- M.corpus[String](lexicon, D.Cons("slept", D.Cons("slept", D.Nil)))
    case score
        D.None =>
            return -1.0
        D.Some(value) =>
            return exp(value)

define outside() : D.Option[Real] !{} =
    let words <- alternatives()
    M.conditional[String](lexicon, D.ord_string, "", words)

define impossible() : D.Option[Real] !{} =
    M.conditional[String](lexicon, D.ord_string, "", D.SetNil)

define unobserved() : D.Option[Real] !{} =
    M.corpus[String](lexicon, D.Cons("wake", D.Nil))

define empty_corpus() : D.Option[Real] !{} =
    M.corpus[String](lexicon, D.Nil)

test "conditioning counts each possible string once" [numbers=float64] =
    expect past() == D.Some(2/3) within 1e-10
    expect outside() == D.Some(0.0)
    expect impossible() == D.None

test "a corpus retains repeated strings and can contain an impossible observation" [numbers=float64] =
    expect joint() == 0.25 within 1e-10
    expect unobserved() == D.None
    expect empty_corpus() == D.Some(0.0)
```

## Fitting the lexicon

The same operations accept a Python scorer. When the support is as small
as this one, a model can hold one trainable weight $\theta_x$ per string
and normalize exactly, $p_\theta(x)=e^{\theta_x}/\sum_y e^{\theta_y}$.
Below, each optimizer step sees a corpus of three observations, two of
*slept* and one of *sleep*. A
[preference update](../objectives.qvr.md#two-responses-to-the-same-prompt)
against a frozen copy of the fitted model then raises the mass of
*slept* relative to *sleep*, and the reference retains the parameters it
had when copied.

```python
from copy import deepcopy
from qvr_lm.distributions import (
    FiniteLanguageModel, Preference, conditional_log_probs, fit_preferences, fit_strings,
)

model = FiniteLanguageModel(["", "sleep", "slept"])
fit_strings(model, [["slept", "sleep", "slept"]] * 4, learning_rate=0.05)
reference = deepcopy(model)
fit_preferences(model, reference, [[Preference("slept", "sleep")]], learning_rate=0.02)
probabilities = conditional_log_probs(model, ["sleep", "slept"]).exp()
```

The [fitting section](../distribution.qvr.md#fitting-a-user-defined-distribution)
of the distribution module states what a model must provide for these
routines, and the [string examples](strings.qvr.md) build a model whose
support is infinite.
