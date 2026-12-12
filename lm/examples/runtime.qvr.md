# Does observing a word increase its mass?

The [runtime](../runtime.qvr.md) selects the model. Here we observe *slept*
and compare its log probability before and after the update.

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
