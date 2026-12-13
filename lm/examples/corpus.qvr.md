# Fit a causal model from a sharded corpus

Suppose a corpus contains several sentences from the same book. A split
based on sentence IDs may put part of a book in training and part in
validation, giving the model access to much of the same vocabulary and
subject matter on both splits. With a group ID for each book,
`Split.select` assigns the entire book to a split by hashing its ID.

Put UTF-8 JSON Lines files under `corpus/`. Each record has a string
`id`, a string `text`, and an optional `group`. Without a group, the
document ID determines the split. Use stable IDs across shards. The
assigned fractions are probabilities for groups, so a small corpus or
a corpus with a few large groups may have very different fractions by
document or token count.

## From a document to a batch

We estimate byte-level byte pair encoding (BPE) merges on the training
split and retain the complete byte alphabet. `encode_documents` adds
start and end tokens before `pack_causal` windows the token sequence.
Each window gets a separate attention row, so a target cannot attend
to words in another document. The token budget includes right padding.
[Hugging Face Tokenizers pipeline](https://huggingface.co/docs/tokenizers/main/guides/pipeline)

When two windows overlap, the shared positions provide context for
the second window. They contribute to the loss only in the first
window. For supervised data, use `CausalExample(tokens, supervise)`
to select the target positions before packing. The first token in
each document is context, and an explicit end token can be a target.

## Resume after a completed update

The cursor counts completed batches. To resume, reconstruct the same
stream and skip the recorded count. Stream construction and collation
must be deterministic, including shard order, tokenization, and batch
boundaries. A stochastic transform can instead run inside the update,
using a generator passed to `save_training_state`.

The checkpoint records model and optimizer parameters, the scheduler
state when present, the cursor, and random-number generator states.
The destination is replaced only after the new checkpoint has been
written. To resume, construct matching model, optimizer, and scheduler
objects and restore them together. A training-state file serves a
different purpose from the weights and tokenizer written by
`Checkpoint.save`, which can be loaded independently for inference.

## Score held-out documents

Install the companion package with the `checkpoints` extra. Save this
program as `fit.py` and run it twice from the directory containing the
corpus shards. Each invocation trains at most two batches and writes
validation scores for the resulting checkpoint. Use a corpus with at
least one group assigned to training and one assigned to validation.

```python
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPT2Config

from qvr_lm import Checkpoint, TokenTrainer
from qvr_lm.corpus import Split, encode_documents, pack_causal, read_jsonl, train_byte_bpe
from qvr_lm.evaluation import (
    EvaluationSpec, evaluate_batches, fingerprint_files, fingerprint_tokenizer, write_report,
)
from qvr_lm.resume import BatchCursor, load_training_state, save_training_state, train_batches

torch.manual_seed(17)
shards = sorted(Path("corpus").glob("*.jsonl"))
split = Split(validation=0.2, test=0.1, seed=17)
packing = {"max_length": 32, "token_budget": 64, "overlap": 4}
tokenizer_path = Path("tokenizer")
state = Path("training.pt")

if tokenizer_path.exists():
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
else:
    training = split.select(read_jsonl(shards), "train")
    tokenizer = train_byte_bpe((doc.text for doc in training), vocab_size=512)
    tokenizer.save_pretrained(tokenizer_path)

def batches(name):
    documents = split.select(read_jsonl(shards), name)
    return pack_causal(
        encode_documents(documents, tokenizer), pad_id=tokenizer.pad_token_id, **packing
    )

dataset = fingerprint_files(shards)
tokenizer_hash = fingerprint_tokenizer(tokenizer)
settings = {"split": asdict(split), "packing": packing}
identity = sha256(json.dumps([dataset, tokenizer_hash, settings], sort_keys=True).encode()).hexdigest()
config = GPT2Config(
    vocab_size=len(tokenizer), n_positions=packing["max_length"], n_layer=1,
    n_head=2, n_embd=16, bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
)
checkpoint = Checkpoint.from_config(config, tokenizer)
trainer = TokenTrainer(checkpoint, learning_rate=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, step_size=10, gamma=0.9)
cursor = (
    load_training_state(
        state, checkpoint.model, trainer.optimizer, identity=identity, scheduler=scheduler
    )
    if state.exists()
    else BatchCursor(identity)
)
for loss in train_batches(trainer.step, batches("train"), cursor, max_steps=2, scheduler=scheduler):
    save_training_state(state, checkpoint.model, trainer.optimizer, cursor, scheduler=scheduler)
    print(cursor.completed, loss)

spec = EvaluationSpec(
    "small GPT-2", fingerprint_files([state]), tokenizer_hash, dataset, "validation", settings
)
report = evaluate_batches(checkpoint, batches("validation"), spec)
write_report("validation.json", report)
```

The report includes the token count and summed log probability, so the
mean gives each scored position equal weight. The validation split can
be used to choose a checkpoint. Keep the test split for the final
comparison. [Comparing scores and running benchmarks](../evaluation.qvr.md)
