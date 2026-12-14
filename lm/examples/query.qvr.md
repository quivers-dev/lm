# Completing a story

A program can fix which operation it performs on a checkpoint while
leaving the choice of model to the calling experiment. This example
contains two such computations. The first, `opening`, calls the
[checkpoint interface](../checkpoint.qvr.md) for the next eight tokens
of a story. The second, `adaptation_gain`, calls the
[adaptation interface](../adaptation.qvr.md) on the same model: it fits
the completion *slept.* to the prompt *The child* and measures the
change in the log probability of that completion after a different
prompt, *The dog*,

$$\log p_{\theta'}(\textit{slept.}\mid\textit{The dog})-\log p_{\theta}(\textit{slept.}\mid\textit{The dog}),$$

where $\theta$ and $\theta'$ are the parameters before and after the
update. A positive gain indicates that the update generalized from one
subject to another.

```qvr
import lm.checkpoint as C
import lm.adaptation as A

export define opening(prompt : String) : String !{} =
    C.complete(prompt, 8)

export define adaptation_gain() : Real !{} =
    A.transfer("The child", " slept.", "The dog", " slept.")
```

To compare two checkpoints, invoke `opening` with the same prompt and
one runtime file per checkpoint. The [runtime module](../runtime.qvr.md)
describes those files, and the [README](../../README.md#run-a-checkpoint-from-qvr)
shows a complete invocation.
