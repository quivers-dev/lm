# Conditioning a string model on a finite event

The lexicon contains the empty string and two words. The
[distribution module](../distribution.qvr.md) can evaluate a corpus or
condition on a set of candidates given a function that returns the log probability of each candidate string.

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

The same operations work with a Python scorer. Here the support is small
enough to normalize one trainable weight per string. The optimizer sees three
corpus observations in each step. The reference retains its initial parameters
while the preference update increases the relative mass of *slept*.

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
