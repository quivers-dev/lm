# Which tokens does the model predict?

Pretraining objectives for causal, masked, and encoder–decoder models
share one loss, the mean negative log probability of a set of target
tokens under the [categorical observation](../likelihood.qvr.md). They
differ in which positions are targets and in what the model may
condition on at each. With targets $T$ and conditioning context $c_t$
for target $t$,

$$\mathcal L(\theta)=-\frac{1}{|T|}\sum_{t\in T}\log p_\theta(w_t\mid c_t).$$

This example takes the three architectures in turn and then considers
how the mean should be taken over a corpus.

## Predicting the next token

In a causal model, $c_t=w_{<t}$: the distribution after *the child*
assigns a probability to the first token of *slept*. To train on raw
text, we score each token that has a preceding token. For supervised
instruction tuning, the same likelihood can include only the tokens of
the response, so that the prompt contributes context at every position
and no terms of its own to the loss.

```python
from qvr_lm import Checkpoint, TokenTrainer

lm = Checkpoint.from_pretrained("roneneldan/TinyStories-1M",
    revision="77f1b168e219585646439073245fe87e56b3023e")
trainer = TokenTrainer(lm, learning_rate=1e-5)
trainer.step(lm.batch(["The child slept.", "The dog lay down."]))
trainer.step(lm.batch(["Who slept?"], targets=[" The child."]))
```

The two calls update the same parameters and retain the optimizer's
moments. To train from random initialization, pass a model configuration
and its tokenizer to `Checkpoint.from_config` and use the same trainer.
To continue pretraining a checkpoint on a new corpus, pass an iterable
of text batches to `trainer.fit`. Each row is a separate text. A causal
pair tokenizes the prompt and continuation independently, so a leading
space in the response can change its first token. For a particular
segmentation or end-of-sequence convention, construct a `Batch` from
token IDs. The Transformers documentation describes
[the task](https://huggingface.co/docs/transformers/en/tasks/language_modeling)
in the same terms.

The choice of target positions is independent of which parameters
receive updates. In low-rank adaptation (LoRA;
[Hu et al., 2021, §4.1](https://doi.org/10.48550/arXiv.2106.09685)), a selected weight matrix
$W\in\mathbb R^{d\times k}$ remains fixed while two learned factors
$B\in\mathbb R^{d\times r}$ and $A\in\mathbb R^{r\times k}$ contribute
an update of rank at most $r$,

$$W'=W+\frac{\alpha}{r}BA.$$

To fit those factors with the same token loss, call `with_adapter` on
the checkpoint before constructing the trainer. The
[checkpoint fitting example](../../README.md#fit-and-retain-a-model)
selects the query and value projections by name.

In a dialogue, a response can itself become part of the prompt for the
next turn. `lm.chat_batch(conversations)` uses the tokenizer's chat
template to mark the assistant spans in each conversation, and the
template must mark those spans with
[generation blocks](https://huggingface.co/docs/trl/main/sft_trainer#train-on-assistant-messages-only).
Thus user and assistant turns can both occur in the input while only
assistant tokens receive labels.

## Reconstructing a token or a span

A masked-token predictor can use material on both sides of a gap: the
context $c_t$ is the corrupted sequence $\tilde w$, and the targets are
the corrupted positions. To estimate a prediction at a particular
position, pass the unaltered text and the position of the token to mask.
For continuing pretraining, `mask_tokens` selects ordinary tokens at
random on each call. Among the selected tokens it replaces 80% with the
mask, draws a random token for 10%, and retains the original token for
10%. The labels at all three kinds of position retain the original IDs.
This is the token corruption rule used to pretrain BERT
([Devlin et al., 2019, §3.1 and app. C.2](https://doi.org/10.18653/v1/N19-1423)), whose
experiments also included a separate next-sentence prediction objective.
A minibatch that draws no target positions has no mean token loss. The
[Transformers collator](https://huggingface.co/docs/transformers/main_classes/data_collator#transformers.DataCollatorForLanguageModeling)
follows the same masking conventions.

```python
from qvr_lm import Checkpoint, TokenTrainer, mask_tokens

encoder = Checkpoint.from_pretrained("google-bert/bert-base-uncased", "masked")
p = encoder.masked_log_probability("the child [MASK] soundly", "slept")
batch = encoder.batch(["the child slept soundly"], mask_positions=[[3]])
TokenTrainer(encoder).step(batch)
```

For an encoder–decoder model, the source and target can have different
lengths. Given a translation pair, `lm.batch(source, targets=translation)`
tokenizes the two sides, and the context for target position $t$ is the
whole source together with the preceding target tokens. For span
corruption ([Raffel et al., 2020](https://doi.org/10.48550/arXiv.1910.10683)), `span_corruption`
replaces the nominated spans in the source with sentinel IDs and
constructs the reconstruction target, in which each sentinel precedes
the tokens it replaced. The IDs and the end token belong to the model's
[tokenizer](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5ForConditionalGeneration).

```python
from qvr_lm import Batch, span_corruption

source, target = span_corruption([4, 5, 6, 7], [(1, 3)], [99, 98], eos=1)
assert source == [4, 99, 7, 1]
assert target == [99, 5, 6, 98, 1]
batch = Batch.from_rows([source], [target], pad_id=0)
```

## Averaging over a corpus

The mean in $\mathcal L$ is over tokens. A two-token target and a
four-token target, each with a log probability of $-6$ nats, together
give a [cross entropy](../../lm.qvr.md#aggregating-token-scores) of
$12/6=2$ nats per token. Averaging the two sentence means would give
$(3+1.5)/2=2.25$ nats per token, since each position in the shorter
sentence would receive twice the weight of a position in the longer one.

```qvr
import lm as L
import std.data as D

define corpus() : D.Option[Real] !{} =
    let summed <- L.total({log_probability = -6.0, tokens = 2}, {log_probability = -6.0, tokens = 4})
    L.cross_entropy(summed)
```

```qvr
test "each predicted token contributes once to corpus entropy" =
    expect corpus() == D.Some(2.0)
```

For a masked model the mean is over the selected masked-token
predictions, which condition on tokens on both sides of a gap.
Exponentiating their mean loss gives a masked-token score whose
conditioning context differs from that of causal perplexity, and the
[checkpoint module](../checkpoint.qvr.md#what-a-masked-token-score-is-not)
explains why the two should not be compared. The
[corpus example](corpus.qvr.md) fits a causal model to documents read
from disk.

## References

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, 4171–4186. [doi:10.18653/v1/N19-1423](https://doi.org/10.18653/v1/N19-1423)
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. arXiv preprint. [doi:10.48550/arXiv.2106.09685](https://doi.org/10.48550/arXiv.2106.09685)
- Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, 21(140), 1–67. [doi:10.48550/arXiv.1910.10683](https://doi.org/10.48550/arXiv.1910.10683)
