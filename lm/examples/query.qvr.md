# Completing a story

A program can select a particular operation on a checkpoint while leaving
the choice of model to the calling experiment. For instance, `opening`
calls the [checkpoint interface](../checkpoint.qvr.md) for the next eight
tokens of a story. The second computation calls [the adaptation
interface](../adaptation.qvr.md) on the same model.

```qvr
import lm.checkpoint as C
import lm.adaptation as A

export define opening(prompt : String) : String !{} =
    C.complete(prompt, 8)

export define adaptation_gain() : Real !{} =
    A.transfer("The child", " slept.", "The dog", " slept.")
```

To compare two checkpoints, invoke `opening` with the same prompt and
one runtime file per checkpoint. To compare a single checkpoint before
and after updating it, `adaptation_gain` fits the completion *slept.* to
*The child* and measures the change in its log probability after *The dog*.
