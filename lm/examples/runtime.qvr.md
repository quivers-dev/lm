# Does observing a word increase its mass?

A gradient step on the log probability of an observed string should
raise the probability of that string, provided the step is small enough.
This example states the comparison once, against the
[runtime interface](../runtime.qvr.md), so that whichever model the
runtime selects is the one tested. We observe *slept* and compute

$$\log p_{\theta'}(\textit{slept})-\log p_{\theta}(\textit{slept}),$$

where $\theta'$ results from one
[update](../runtime.qvr.md#updating-the-distribution) on that
observation.

```qvr
import std.data as D
import lm.runtime as R

export define gain() : D.Option[Real] !{} =
    let before <- R.log_mass("slept")
    let loss <- R.observe("slept")
    let after <- R.log_mass("slept")
    case (before, after)
        (D.Some(a), D.Some(b)) =>
            return D.Some(b - a)
        (_, _) =>
            return D.None
```

The [distribution example](distribution.qvr.md) carries out the same
kind of update on a model defined directly in Python.
