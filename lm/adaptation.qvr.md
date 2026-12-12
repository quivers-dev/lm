# Updating a checkpoint in QVR

Does adapting a model to *the child slept* change its prediction after
*the dog*? To measure the change, we need to score the same continuation
before and after fitting. The following computation returns the difference
in log probability, with one update for each example in the list. The
[story experiment](examples/query.qvr.md) makes this comparison using the
same runtime configuration as an ordinary [checkpoint query](checkpoint.qvr.md).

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

A completion pairs a prompt with its response for a causal model, or a
source with its target for an encoder–decoder model. For a masked model,
the index selects a token in the original sentence after tokenization,
including any special tokens. The evaluation context for that model
contains one mask and the target names the candidate token.

The provider keeps one optimizer across the examples in a run. Invoking
`qvr run` again reloads the checkpoint selected in the runtime file. In
Python, passing the fitted model to `save` retains it for another run.

```qvr
export define transfer(prompt : String, response : String, context : String, target : String) : Real !{} =
    gain(D.Cons(Completion(prompt, response), D.Nil), context, target)
```
