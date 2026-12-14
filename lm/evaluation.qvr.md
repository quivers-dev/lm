# Comparing language models on held-out data

Suppose that two models score *fell asleep* after *the child*. The
difference of their log probabilities is a log likelihood ratio on that
continuation, and it says which model found the observed text more
probable and by how much. To compare the models on a corpus we aggregate
such differences, and the aggregate is meaningful only if both models
were asked the same question: the same text, divided into the same
scored units.

This module defines the per-token comparison in QVR and describes the
Python functions that produce held-out likelihood reports and run named
benchmark tasks. We first state the quantities and the condition under
which two scores are comparable, then the reports, and then the
benchmark interface.

## The mean log likelihood ratio

Let two models assign a held-out corpus the total log probabilities
$\ell_1$ and $\ell_2$ in nats over $N$ scored tokens each. Their
[cross entropies](../lm.qvr.md#aggregating-token-scores) are
$H_k=-\ell_k/N$, and the *mean log ratio*

$$\frac{\ell_1-\ell_2}{N}=H_2-H_1$$

is the average number of nats per token by which the first model is
better. Its exponential is the ratio of the two
[perplexities](https://en.wikipedia.org/wiki/Perplexity),
$\mathrm{PPL}_2/\mathrm{PPL}_1$.

The division is legitimate only when both sums range over the same $N$
predictions. If the models tokenize the text differently, or mask
different positions, then $N_1\neq N_2$ and neither count is the right
denominator. {qvr:ref}`mean_log_ratio` thus returns `D.None` when the
token counts differ, and also when both are zero. Equal counts are a
necessary condition for comparability, not a sufficient one, since two
tokenizers can produce the same number of tokens from different
segmentations.

```qvr
import lm as LM
import std.data as D

export define mean_log_ratio(first : LM.Score, second : LM.Score) : D.Option[Real] !{} =
    if first.tokens > 0 && first.tokens == second.tokens then
        return D.Some((first.log_probability - second.log_probability) / real(first.tokens))
    else
        return D.None

define equally_scored() : D.Option[Real] !{} =
    mean_log_ratio({log_probability = -4.0, tokens = 2}, {log_probability = -7.0, tokens = 2})

define differently_scored() : D.Option[Real] !{} =
    mean_log_ratio({log_probability = -4.0, tokens = 2}, {log_probability = -7.0, tokens = 3})

define empty_corpora() : D.Option[Real] !{} =
    mean_log_ratio({log_probability = 0.0, tokens = 0}, {log_probability = 0.0, tokens = 0})
```

```qvr example [numbers=float64]
expect equally_scored() == D.Some(1.5)
expect differently_scored() == D.None
expect empty_corpora() == D.None
```

When the tokenizations differ, the total log probabilities remain
comparable as long as each is the probability of the same text, and they
can be normalized by a unit that does not depend on the model. For a
corpus of $C$ characters, $-\ell/(C\log 2)$ is the cross entropy in bits
per character, and the corresponding quantity with the number of UTF-8
bytes is bits per byte.

## Likelihood reports

In Python, [`qvr_lm.evaluation`](../qvr_lm/evaluation.py) produces a
`LikelihoodReport` holding the summed log probability, the number of
observations, and the unit in which they are counted, from which it
derives the cross entropy and the perplexity as above. The sums are
accumulated in double precision before any division.

`evaluate_batches` scores the selected target positions of a
[checkpoint](checkpoint.qvr.md) and reports the unit `token` for a causal
or encoder–decoder model and `masked_token` for a masked-token
predictor, whose conditionals are not factors of a string probability.
`evaluate_strings` scores complete outcomes with any model exposing
`log_mass`, for instance a [probabilistic grammar](structured.qvr.md) or
a [backoff n-gram model](ngram.qvr.md), and reports the unit `string`: its
denominator is the number of strings, so its cross entropy is in nats
per string. The [corpus example](examples/corpus.qvr.md) writes such a
report for a validation split.

Each report carries an `EvaluationSpec` naming the model, its revision,
the tokenizer, the dataset, and the split. `fingerprint_tokenizer`
hashes a fast tokenizer's vocabulary, special tokens, and template, and
`fingerprint_files` hashes the contents of corpus shards or weight
files, so that two reports can be checked for a common tokenizer and
dataset before their numbers are compared.

## Evaluate on a benchmark task

The `benchmarks` extra installs an adapter for the
[LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).
`evaluate_benchmarks` accepts a causal or encoder–decoder `Checkpoint`,
or a model implementing the harness's own inference interface, and the
harness chooses the instances, the prompt format, and the metric for
each named task.

```python
from qvr_lm.evaluation import EvaluationSpec, evaluate_benchmarks, write_report

# checkpoint is a loaded causal or encoder–decoder model.
spec = EvaluationSpec(
    model="story-checkpoint",
    revision=weights_sha,
    tokenizer=tokenizer_sha,
    dataset="ARC Easy",
    split="test",
)
report = evaluate_benchmarks(checkpoint, ["arc_easy"], spec, fewshot=0, seed=17)
write_report("arc-easy.json", report)
```

The returned report includes the task configuration, the harness
version, the few-shot count, the seed, and any limit on the number of
evaluated instances. Use a model revision or a digest of local weights
for `revision`, and `fingerprint_tokenizer` for the tokenizer's
identity. For a custom or revised dataset, record the dataset revision
or digest alongside the split.

Held-out likelihood measures how well a model predicts text, and a
benchmark measures how well its predictions serve a task, and the two
can disagree. The [surprisal module](surprisal.qvr.md) decomposes a
likelihood by position, which localizes a difference between two models
to the words that produce it.
