# The likelihood of an observed token

Given the logits at a position and the ID of the observed token, we can
score the observation under the same categorical distribution for any
vocabulary. The static argument `vocab` fixes the width of each row.
In a batch, each row of logits corresponds to one scored position. The
[pretraining examples](examples/pretraining.qvr.md) construct these rows
from text, and the [corpus scoring functions](../lm.qvr.md#aggregating-token-scores)
combine observations across sequences.

```qvr
object Out : Real 1
program emission[vocab : Nat](scores : Real[Fin vocab]) : Out -> Out
    observe token <- Categorical(logits=scores)
    return token
export emission
```

Which positions contribute rows depends on the training task. A causal
model predicts the token one place to the right of the input, while a
masked model predicts the token removed from the input at the same
position. The decoder of a conditional model predicts each target given
the source and the preceding target tokens.
