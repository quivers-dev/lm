# Calling a user-defined string model from QVR

A model written in QVR can pass its scoring function directly to
[distribution queries](distribution.qvr.md). A model written in Python
can expose the same query to a QVR consumer by registering a factory in
its Python project's `pyproject.toml`. For a package named `prosody` with
a function `prosody.model.load`, use the following declaration.

```toml
[project.entry-points."qvr_lm.distributions"]
prosody = "prosody.model:load"
```

Install both Python distributions in the QVR environment. The runtime
entry `{"name":"lm_distribution","options":{"model":"prosody","options":{"words":["sleep","slept"]}}}`
calls `load(words=["sleep", "slept"])`. The following factory is sufficient
to run the example with a fresh model. A factory for pretrained weights
can read its parameters from a checkpoint at the same point.

```python
# prosody/model.py
from qvr_lm import FiniteLanguageModel

def load(*, words):
    return FiniteLanguageModel(words)
```

The Python model can implement `log_mass(text)` for scoring,
`sample(generator=...)` for sampling, or both. A Python scorer returns a
scalar floating tensor and represents zero probability by negative infinity.
The corresponding QVR call returns `D.None` for an impossible string and
`D.Some(value)` for a finite log probability.

```qvr
import std.data as D

effect CompleteScore
    lookup : String -> (Bool * Real)
instance scoring : CompleteScore
handler lm_distribution_score for CompleteScore : (Bool * Real) -> (Bool * Real) [coverage=total, implementation=foreign]
    lookup resumes 1

define score_pair(word : String) : (Bool * Real) !{} =
    handle scoring with lm_distribution_score in
        perform scoring.lookup(word)


export define log_mass(word : String) : D.Option[Real] !{} =
    let pair <- score_pair(word)
    case pair
        (possible, value) =>
            if possible then
                return D.Some(value)
            else
                return D.None

effect CompleteDraw
    draw : Int -> String
instance sampling : CompleteDraw
handler lm_distribution_draw for CompleteDraw : String -> String [coverage=total, implementation=foreign]
    draw resumes 1

export define sample(seed : Int) : String !{} =
    handle sampling with lm_distribution_draw in
        perform sampling.draw(seed)
```

## Updating the distribution

A trainable module retains the gradient from `log_mass` to its parameters.
`observe` takes one likelihood step and `prefer` takes one direct preference
step over two complete outcomes. Both return the loss before the update.
The optimizer persists across these calls in the same run. The first
preference call takes a frozen copy of the current model for subsequent
preference updates. In Python the caller can also pass a separate
reference to `DistributionProvider`.

```qvr
effect CompleteUpdate
    observe : String -> Real
    prefer : String * String -> Real
instance fitting : CompleteUpdate
handler lm_distribution_update for CompleteUpdate : Real -> Real [coverage=total, implementation=foreign]
    observe resumes 1
    prefer resumes 1

export define observe(word : String) : Real !{} =
    handle fitting with lm_distribution_update in
        perform fitting.observe(word)

export define prefer(chosen : String, rejected : String) : Real !{} =
    handle fitting with lm_distribution_update in
        perform fitting.prefer(chosen, rejected)
```

To try this with the example lexicon, save the following as `runtime.json`.
Then run the [lexicon experiment](examples/runtime.qvr.md) with
`qvr run lm/examples/runtime.qvr.md gain --runtime runtime.json`.

```json
{"providers":["core",{"name":"lm_distribution","options":{"model":"lexicon",
 "options":{"words":["","sleep","slept"]},"learning_rate":0.05}}]}
```
