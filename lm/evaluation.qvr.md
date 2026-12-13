# Comparing language models on held-out data

Suppose two models score *fell asleep* after *the child*. Their
log probability difference is a log likelihood ratio on the specified
continuation. For a corpus, we can take the mean of those differences
per scored token if both models use the same encodings and masks.
The counts below check one necessary condition for this comparison.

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

For a conditional generation or prediction task, Python's
`evaluate_batches` reports the scores of the selected target positions
and distinguishes masked-token conditionals from token likelihood.
`evaluate_strings` scores complete outcomes with any model exposing
`log_mass`, including a probabilistic grammar or a backoff n-gram
model. Its denominator is the number of strings.
[Scoring a held-out corpus](examples/corpus.qvr.md)

## Evaluate on a benchmark task

The `benchmarks` extra installs the LM Evaluation Harness adapter.
Pass a causal or encoder–decoder `Checkpoint` or a model implementing
the harness's inference interface. The harness chooses the instances,
prompt format, and metric for each named task.
[Harness task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/docs/task_guide.md)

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

The report includes the task configuration returned by the harness,
the harness version, the few-shot count, the seed, and any limit on the
number of evaluated instances. Use a model revision or a digest of local
weights for `revision` and `fingerprint_tokenizer` for a fast tokenizer's
identity. For a custom or revised dataset, record the dataset revision
or digest alongside the split.
