# The likelihood of an observed token

Every token-level training objective in this package reduces to the same
observation: at some position the model produces a vector of logits
$z\in\mathbb{R}^{V}$, the token that actually occurred has ID $y$, and
the loss is the negative log probability of $y$ under the
[categorical distribution](https://en.wikipedia.org/wiki/Categorical_distribution)
that the logits define,

$$-\log p(y\mid z)=-z_y+\log\sum_{v=1}^{V}e^{z_v}.$$

The tasks differ only in which positions are scored and in what context
the logits at each position were computed. This module isolates the
shared observation as a single
[QVR program](https://quivers.dev/reference/qvr/probabilistic-programs/),
so that causal, masked, and encoder–decoder training differ in their
batches and not in their likelihood.

```qvr
object Out : Real 1
program emission[vocab : Nat](scores : Real[Fin vocab]) : Out -> Out
    observe token <- Categorical(logits=scores)
    return token
export emission
```

The static argument `vocab` fixes the width of each row of logits. In a
batch, each row corresponds to one scored position, and the rows are
conditionally independent given their logits, so the log likelihood of a
batch with scored positions $\mathcal{S}$ is

$$\log p(y_{\mathcal{S}}\mid z_{\mathcal{S}})=\sum_{i\in\mathcal{S}}\log\mathrm{softmax}(z_i)_{y_i}.$$

Maximizing it is minimizing the summed cross entropy between the observed
tokens and the predicted distributions. The Python `TokenTrainer`
specializes {qvr:ref}`emission` to the vocabulary size of a checkpoint
and minimizes the mean of this quantity over $\mathcal{S}$ through
Quivers' [stochastic variational
inference](https://quivers.dev/guides/inference-svi/) loop, retaining the
gradient from the observation to the checkpoint parameters.

Which positions belong to $\mathcal{S}$ depends on the task. A causal
model predicts the token one place to the right of each input position.
A masked model predicts the token removed from the input at the same
position. The decoder of a conditional model predicts each target token
given the source and the preceding target tokens. The
[pretraining examples](examples/pretraining.qvr.md) construct the rows
for each task from text, and the
[corpus score](../lm.qvr.md#aggregating-token-scores) combines the
resulting log probabilities across sequences. The
[recurrent model](recurrent.qvr.md) applies the same observation to a
network that is itself written in QVR.
