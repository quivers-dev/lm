# Calling a user-defined string model from QVR

A model written in QVR can pass its scoring function directly to the
[distribution queries](distribution.qvr.md). A model written in Python,
such as a network with trained weights, cannot: a QVR program is checked
and built without reference to any particular Python object. The two are
connected at run time. The QVR side declares an
[effect](https://quivers.dev/reference/qvr/effects-and-handlers/) whose
operations ask for a score, a sample, or an update, and a provider
selected when the program is invoked answers those operations with a
Python model.

This module declares the effects and exports the four operations that a
QVR program calls: {qvr:ref}`log_mass`, {qvr:ref}`sample`,
{qvr:ref}`observe`, and {qvr:ref}`prefer`. We first describe how a Python
project registers a model, then the scoring and sampling operations, and
then the two updates. The [lexicon experiment](examples/runtime.qvr.md)
uses them to measure the effect of one observation.

## Registering a model

A Python project exposes a model by registering a factory under the
entry-point group `qvr_lm.distributions` in its `pyproject.toml`. For a
package named `prosody` with a function `prosody.model.load`, the
declaration is as follows.

```toml
[project.entry-points."qvr_lm.distributions"]
prosody = "prosody.model:load"
```

With both Python distributions installed in the QVR environment, the
runtime entry
`{"name":"lm_distribution","options":{"model":"prosody","options":{"words":["sleep","slept"]}}}`
calls `load(words=["sleep", "slept"])`. The following factory suffices
to run the example with a fresh model. A factory for pretrained weights
would read its parameters from a checkpoint at the same point.

```python
# prosody/model.py
from qvr_lm import FiniteLanguageModel

def load(*, words):
    return FiniteLanguageModel(words)
```

## Scoring and sampling

The Python model implements `log_mass(text)`, `sample(generator=...)`, or
both, the interface of a
[string distribution](distribution.qvr.md#fitting-a-user-defined-distribution).
A scorer returns a scalar floating tensor $\log p(w)$ in nats and
represents probability zero by $-\infty$. Since a QVR `Real` is finite,
the foreign handler returns a pair of a Boolean and a value, and
{qvr:ref}`log_mass` converts it to the convention of the other modules:
`D.None` for an impossible string and `D.Some(value)` for a finite log
probability. {qvr:ref}`sample` takes an integer seed and returns one
complete string.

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

A trainable module retains the gradient from `log_mass` to its
parameters $\theta$, and two operations take one optimizer step each.
{qvr:ref}`observe` takes a maximum-likelihood step on the loss
$-\log p_\theta(w)$. {qvr:ref}`prefer` takes a step on the
[direct preference loss](objectives.qvr.md#two-responses-to-the-same-prompt)
for a chosen and a rejected string,

$$\log\Bigl(1+\exp\bigl(-\beta\,\bigl[\log\tfrac{p_\theta(w_c)}{p_{\mathrm{ref}}(w_c)}-\log\tfrac{p_\theta(w_r)}{p_{\mathrm{ref}}(w_r)}\bigr]\bigr)\Bigr).$$

Both return the loss before the update, so that a program can report how
the loss changes across calls. The optimizer persists across the calls of
one run. The first call to {qvr:ref}`prefer` freezes a copy of the
current model as the reference $p_{\mathrm{ref}}$ for the preference
updates that follow. In Python, the caller can instead pass a separate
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

To try these operations with the example lexicon, save the following as
`runtime.json` and run the [lexicon experiment](examples/runtime.qvr.md)
with `qvr run lm/examples/runtime.qvr.md gain --runtime runtime.json`.

```json
{"providers":["core",{"name":"lm_distribution","options":{"model":"lexicon",
 "options":{"words":["","sleep","slept"]},"learning_rate":0.05}}]}
```

A potential worry about this arrangement is that the QVR program no
longer determines its own result: the same source yields different
numbers under different runtime files. This is the intended division of
labor. The program fixes which quantities are computed and in what order,
the [package lock](https://quivers.dev/reference/qvr/packages/) fixes the
QVR code, and the runtime file names the model, so an experiment is
reproducible when all three are recorded. The
[checkpoint module](checkpoint.qvr.md) applies the same design to
pretrained networks, and the [adaptation module](adaptation.qvr.md) to
their updates.
