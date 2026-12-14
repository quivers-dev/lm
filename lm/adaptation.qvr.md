# Updating a checkpoint in QVR

Does adapting a model to *the child slept* change its prediction after
*the dog*? The question is about generalization: an update fitted to one
example moves parameters that every other prediction shares. To answer
it, we need to score the same continuation before and after fitting,
under the same weights except for the update.

This module exports that measurement. {qvr:ref}`gain` takes a list of
training examples, a context, and a target, and returns the change in
the target's log probability,

$$\mathrm{gain}=\log p_{\theta'}(y\mid c)-\log p_{\theta}(y\mid c),$$

where $\theta'$ results from one optimizer step per example, taken in
order from $\theta$. A positive gain means that the updates made the
target more probable in that context, by a factor of $e^{\mathrm{gain}}$.
The [story experiment](examples/query.qvr.md) runs it with the same
runtime configuration as an ordinary [checkpoint
query](checkpoint.qvr.md).

## Examples and updates

An `Example` is one of two kinds. A `Completion` pairs a prompt with its
response for a causal model, or a source with its target for an
encoder–decoder model, and its loss is the mean negative log probability
of the response tokens under the
[categorical observation](likelihood.qvr.md). A `MaskedPosition` names a
sentence and the index of one token, counted after tokenization and
including any special tokens. That token is replaced by the mask, and
the loss is the negative log probability of restoring it. For a masked
model, the evaluation context likewise contains one mask and the target
names the candidate token.

The effect has three operations: `supervise` and `restore_token` each
take one update and return the loss before it, and `assess` scores the
target without updating. The handler threads one optimizer through the
examples of a run, so later examples see the moments accumulated on
earlier ones.

```qvr
import std.data as D

export family Example : Type
    constructor Completion : String * String -> Example
    constructor MaskedPosition : String * Int -> Example

effect Adaptation
    supervise : String * String -> Real
    restore_token : String * Int -> Real
    assess : String * String -> Real
instance adaptation : Adaptation

handler lm_adapt_checkpoint for Adaptation : Real -> Real [coverage=total, implementation=foreign]
    supervise resumes 1
    restore_token resumes 1
    assess resumes 1

define updates(xs : D.List[Example]) : Real !{adaptation} =
    case xs
        D.Nil =>
            return 0.0
        D.Cons(example, rest) =>
            case example
                Completion(prompt, target) =>
                    let loss <- perform adaptation.supervise(prompt, target)
                    updates(rest)
                MaskedPosition(sentence, index) =>
                    let loss <- perform adaptation.restore_token(sentence, index)
                    updates(rest)

export define gain(xs : D.List[Example], context : String, target : String) : Real !{} =
    handle adaptation with lm_adapt_checkpoint in
        let before <- perform adaptation.assess(context, target)
        let loss <- updates(xs)
        let after <- perform adaptation.assess(context, target)
        return after - before
```

Invoking `qvr run` again reloads the checkpoint named in the runtime
file, so each run starts from the same $\theta$. In Python, passing the
fitted model to `save` retains it. {qvr:ref}`transfer` is the special case
of a single completion.

```qvr
export define transfer(prompt : String, response : String, context : String, target : String) : Real !{} =
    gain(D.Cons(Completion(prompt, response), D.Nil), context, target)
```

## Which parameters move

The update can change every weight of the network or a small set of
added ones. In low-rank adaptation (LoRA), a selected weight matrix
$W\in\mathbb{R}^{d\times k}$ stays fixed, and the layer instead applies

$$W'=W+\frac{\alpha}{r}\,BA,\qquad B\in\mathbb{R}^{d\times r},\quad A\in\mathbb{R}^{r\times k},$$

with $r\ll\min(d,k)$ ([Hu et al., 2021](https://doi.org/10.48550/arXiv.2106.09685)). Only $A$ and $B$ are
trained, which is $r(d+k)$ parameters in place of $dk$, and since $B$ is
initialized to zero, $W'=W$ before the first step. The update to the
layer has rank at most $r$, whatever the data.

When the runtime file names an `adapter` directory alongside the
checkpoint `source`, the provider loads the adapter as trainable and the
operations above update its factors alone. The loss, the examples, and
the measured gain are defined exactly as before, since the choice of
target positions is independent of the choice of trainable parameters.
The [pretraining examples](examples/pretraining.qvr.md) attach an adapter
in Python, and the [objectives module](objectives.qvr.md) gives the
losses for updates driven by preferences or rewards instead of observed
text.

## References

- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. arXiv preprint. [doi:10.48550/arXiv.2106.09685](https://doi.org/10.48550/arXiv.2106.09685)
