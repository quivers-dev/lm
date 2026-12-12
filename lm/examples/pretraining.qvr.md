# Which tokens does the model predict?

In a causal model, the distribution after *the child* assigns a
probability to the first token of *slept*. To train on raw text, we
score each token for which the sequence contains a preceding token.
For supervised instruction tuning, the same likelihood can include
only the tokens in the response under the [categorical observation](../likelihood.qvr.md),
so the prompt contributes context at
every position and contributes no terms of its own to the loss.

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
and its tokenizer to `Checkpoint.from_config` and use the same
trainer. To continue pretraining a checkpoint on a new corpus, pass an
iterable of text batches to `trainer.fit`. Each row is a separate text.
A causal pair tokenizes the prompt and continuation independently, so a
leading space in the response can change its first token. For a particular
segmentation or end-of-sequence convention, construct a `Batch` from token
IDs. [Transformers causal language modeling](https://huggingface.co/docs/transformers/en/tasks/language_modeling)

The choice of target positions is independent of which parameters receive
updates. In low-rank adaptation (LoRA), a selected weight matrix $W$
remains fixed while two learned factors contribute an update
$(\alpha/r)BA$ of rank at most $r$. To fit those factors with the same
token loss, call `with_adapter` on the checkpoint before constructing the
trainer. The [checkpoint fitting example](../../README.md#fit-and-retain-a-model)
selects the query and value projections by name. [Hu et al. (2021,
§4.1)](https://arxiv.org/abs/2106.09685v2)

In a dialogue, a response can itself become part of the prompt for the
next turn. `lm.chat_batch(conversations)` uses the tokenizer's chat
template to mark the assistant spans in each conversation. The template
must mark those spans with generation blocks. Thus user and assistant
turns can both occur in the input while only assistant tokens receive
labels. [Chat templates](https://huggingface.co/docs/trl/main/sft_trainer#train-on-assistant-messages-only)

## Reconstructing a token or a span

A masked-token predictor can use material on both sides of a gap. To
estimate a prediction at a particular position, pass the unaltered text
and the position of the token to mask. For continuing pretraining,
`mask_tokens` selects ordinary tokens at random on each call. Among
the selected tokens it replaces 80% with the mask, draws a random token
for 10%, and retains the original token for 10%. The labels at all
three kinds of position retain the original IDs. This is the token
corruption rule used to pretrain BERT. The BERT experiments also included
a separate next-sentence prediction objective. A minibatch that draws
no target positions has no mean token loss. [Devlin et al. (2019, §3.1 and App. C.2)](https://aclanthology.org/N19-1423/)
and [Transformers masking conventions](https://huggingface.co/docs/transformers/main_classes/data_collator#transformers.DataCollatorForLanguageModeling)

```python
from qvr_lm import Checkpoint, TokenTrainer, mask_tokens

encoder = Checkpoint.from_pretrained("google-bert/bert-base-uncased", "masked")
p = encoder.masked_log_probability("the child [MASK] soundly", "slept")
batch = encoder.batch(["the child slept soundly"], mask_positions=[[3]])
TokenTrainer(encoder).step(batch)
```

For an encoder–decoder model, the source and target can have different
lengths. Given a translation pair, `lm.batch(source, targets=translation)`
tokenizes the two sides. During fitting, the decoder receives the preceding
target tokens at each predicted position. For span
corruption, `span_corruption` replaces the nominated spans in the source
with sentinel IDs and constructs the reconstruction target. The IDs and EOS
belong to the model's tokenizer. [T5 span corruption](https://huggingface.co/docs/transformers/en/model_doc/t5#transformers.T5ForConditionalGeneration)

```python
from qvr_lm import Batch, span_corruption

source, target = span_corruption([4, 5, 6, 7], [(1, 3)], [99, 98], eos=1)
assert source == [4, 99, 7, 1]
assert target == [99, 5, 6, 98, 1]
batch = Batch.from_rows([source], [target], pad_id=0)
```

## Averaging over a corpus

A two-token target with a log probability of −6 nats and a four-token
target with a log probability of −6 nats together give a cross entropy
of two nats per token. Averaging the two sentence means would give
2.25 nats per token, since it would give each position in the shorter
sentence twice the weight of a position in the longer one.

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

For a masked model the mean is over the selected masked-token predictions.
These predictions condition on tokens on both sides of a gap.
Exponentiating their mean loss gives a masked-token score whose
conditioning context differs from that of causal perplexity.
