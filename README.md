# Language models in QVR

A language model assigns a probability $p(w)$ to each finite string $w$
over an alphabet $\Sigma$, with total mass one across strings of all
lengths,

$$\sum_{w\in\Sigma^{*}}p(w)=1.$$

One way to
construct such a distribution is to [draw the length and a latent class
for the whole string](lm/strings.qvr.md), then draw that many symbols from
the class-specific distribution. Another is to draw each symbol
and a final stop symbol in sequence, as in the [n-gram model](lm/ngram.qvr.md).
For an autoregressive model to assign all its mass to finite strings, the
probability of eventually stopping must be one.

The choice of model determines which questions we can ask of it. An n-gram
model can score the next symbol after a prefix. A probabilistic grammar can
assign probability to a string by summing over its parses. Both can fit
the same observations, though the computations giving rise to their
string probabilities differ. A masked-token predictor estimates conditional
probabilities at gaps. To turn such predictions into a distribution on
strings, we need to specify how a complete string is generated.

## Which operations does my model need?

A model can implement the operations in one row and use the corresponding
tooling independently of the others. QVR accepts scoring and sampling
computations as function arguments. A Python module can expose a model to
`qvr run` through a [registered factory](lm/runtime.qvr.md).

| What the model provides | What a user can do |
| --- | --- |
| A log probability for each complete string | Score a corpus, sum the probabilities of alternative encodings, or condition on a finite event. With differentiable scores, fit observations or pairwise and ranked preferences through Quivers. [String distributions](lm/distribution.qvr.md) |
| A sampler | Estimate event probabilities or use sampled strings to teach a student. With a differentiable string score as well, update the model from rewards on its own samples. [Sample a user-defined model](lm/runtime.qvr.md) |
| A next-symbol distribution with a stop decision | Score prefixes and terminated strings, or draw a continuation. Existing causal and encoder–decoder checkpoints can expose this interface for each fixed input. [Autoregression](lm/autoregressive.qvr.md) |
| The same next-symbol distribution, read one position at a time | Report the surprisal of each symbol and the entropy of the distribution it was drawn from, add subword surprisals into word surprisals, and move the probability of a word boundary to the word it ends. [Surprisal and entropy](lm/surprisal.qvr.md) |
| A joint probability for a string and a latent analysis | Sum over an enumerable set of analyses. For a larger latent space, use a proposal with known probabilities and support covering the posterior to fit a marginal-likelihood bound. [Latent-variable estimation](lm/estimation.qvr.md) |
| A whole-string log weight and a noise distribution that can be sampled and scored | Fit the log weights and estimate the global log normalizer by noise-contrastive estimation. [Estimating a global normalizer](lm/estimation.qvr.md#estimating-a-global-normalizer) |
| A network that predicts clean tokens from a noisy sequence | Pair it with a length law and a reverse masking process, train by denoising, and draw complete strings. For short strings, sum over reveal histories to get exact probabilities. [Mask diffusion](lm/diffusion.qvr.md) |

The package includes [latent-class string models](lm/strings.qvr.md),
[additive and interpolated n-grams](lm/ngram.qvr.md), [recurrent
networks](lm/recurrent.qvr.md), and [hidden Markov models and probabilistic
context-free grammars](lm/structured.qvr.md). The [checkpoint
interface](lm/checkpoint.qvr.md) loads weights and a tokenizer for inference
or [fine-tuning](lm/adaptation.qvr.md). The [main literate module](lm.qvr.md)
relates the model families to their scoring rules. The [references](REFERENCES.md)
are organized by the modeling or estimation problem they address.

The [corpus example](lm/examples/corpus.qvr.md) trains a tokenizer on the
training split, resumes a causal fit from its saved batch position, and
writes held-out scores. The [evaluation module](lm/evaluation.qvr.md)
covers corpus likelihood and named tasks from the LM Evaluation Harness.
The [surprisal example](lm/examples/surprisal.qvr.md) compares the
word-by-word surprisal of an agreeing and a non-agreeing verb under a
short and a long history.

## Add to a QVR project

With the Quivers `layers` extra installed, run `qvr add lm` from a
project containing `qvr.toml`. This records the dependency in the
manifest and pins the registry version and source commit in `qvr.lock`.
To work against a local checkout, use `qvr add lm --path /path/to/lm`.
The [Quivers package guide](https://quivers.dev/reference/qvr/packages/)
describes manifests and lockfiles.

The QVR package depends on the standard library. Import the modules for
the model or objective you need, for instance `import lm.strings as S` for
whole-string probabilities or `import lm.objectives as O` for preference
losses. The companion Python distribution, `qvr-lm`, provides the tensor
and training interfaces. Its `checkpoints` extra installs Transformers,
its `adapters` extra adds parameter-efficient fine-tuning, and its
`benchmarks` extra installs the LM Evaluation Harness integration.

## Train a model on complete strings

A hidden Markov model can assign positive probability to the same string
along several paths. `log_mass` sums the joint probabilities of those paths, so the training data
below contain only token IDs. The empty tuple denotes the empty string.

```python
from copy import deepcopy
from qvr_lm import Preference, fit_preferences, fit_strings
from qvr_lm.structured import HiddenMarkovModel

model = HiddenMarkovModel(vocabulary=2, states=3)
fit_strings(model, [[(), (0, 1), (0, 1)]] * 4, learning_rate=0.02)
reference = deepcopy(model)
fit_preferences(model, reference, [[Preference((0, 1), (1, 0))]], learning_rate=0.01)
log_probability = model.log_mass((0, 1))
```

The same calls accept a user-defined module implementing `log_mass(word)`.
The [structured examples](lm/examples/structured.qvr.md) compute a
string probability independently by enumerating the paths or derivations.

## Run a checkpoint from QVR

Use Python 3.14 or later. From this package directory, install the
checkpoint provider in the same environment as `qvr` and build against
the lockfile generated for the checkout.

```sh
python -m pip install -e '.[checkpoints]'
qvr lock
qvr fetch
qvr build --offline
```

Save the following selection as `runtime.json`. The revision identifies
both the weights and the tokenizer of the
[TinyStories-1M checkpoint](https://huggingface.co/roneneldan/TinyStories-1M/tree/77f1b168e219585646439073245fe87e56b3023e)
used in the example. For a checkpoint already on disk, set `source` to
the directory and `local_files_only` to `true`.

```json
{
  "providers": [
    "core",
    {"name": "lm", "options": {
      "source": "roneneldan/TinyStories-1M",
      "revision": "77f1b168e219585646439073245fe87e56b3023e",
      "task": "causal"
    }}
  ]
}
```

```sh
qvr run lm/examples/query.qvr.md opening '"Once upon a time"' --runtime runtime.json
qvr run lm/examples/query.qvr.md adaptation_gain --runtime runtime.json
```

The first command returns the decoded continuation. The second updates
the checkpoint in memory and returns a difference in log probability in
nats. The [calling module](lm/examples/query.qvr.md) uses ordinary QVR
imports. The runtime file selects the model revision independently of the QVR
package lock.

## Fit and retain a model

```python
from qvr_lm import Checkpoint, TokenTrainer

lm = Checkpoint.from_pretrained(
    "roneneldan/TinyStories-1M",
    revision="77f1b168e219585646439073245fe87e56b3023e",
)
batch = lm.batch(["The child", "The dog"], targets=[" slept.", " woke up."])
trainer = TokenTrainer(lm, learning_rate=1e-5)
loss = trainer.step(batch)
log_probs, token_counts = lm.score(batch)
lm.save("story-checkpoint")
```

For a causal checkpoint, `lm.terminated_log_probability(token_ids)` scores
a complete token string, including termination. `lm.log_probability(prompt,
completion)` scores just the continuation under the specified prompt.
Token strings and decoded text can define different sample spaces. If
several token sequences decode to the same text, its probability is the
sum over those sequences. To score a text one word at a time,
`text_surprisals(lm, text)` returns the surprisal of each
whitespace-delimited word and of stopping, in nats. Given the set of
tokens that begin a word, it also applies the
[boundary correction](lm/surprisal.qvr.md#word-boundaries-that-the-next-symbol-reveals).

The trainer specializes the [categorical observation](lm/likelihood.qvr.md)
to the vocabulary size and uses Quivers' stochastic variational inference
(SVI) training loop to minimize mean negative log likelihood over the
supervised tokens. The forward pass
retains the gradient from this observation to the checkpoint parameters.
For each row, `score` returns the summed token log probability and the
number of scored tokens.

To fit a low-rank adapter, install `python -m pip install '.[adapters]'`
and attach a PEFT configuration before constructing the trainer. For
GPT-Neo, for instance, `adapted = lm.with_adapter(LoraConfig(r=8,
lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))`
uses `LoraConfig` from `peft`. Training then updates the adapter.
`adapted.save(directory)` writes its weights and tokenizer. To reopen it,
load the same base revision and call `base.load_adapter(directory)`.
The QVR provider also accepts an `adapter` directory alongside `source`.
The [PEFT guide](https://huggingface.co/docs/peft/en/quicktour) lists the
available adapter configurations.

## Which objective fits the data?

The choice of training objective depends on what the observations tell us
about a prediction. A preferred continuation, for instance, identifies
one member of a pair, while a scalar task reward can be assigned to any
continuation the policy samples.

| Observations | Operation | Worked source |
| --- | --- | --- |
| A length law and class-specific symbol probabilities | Compute the probability of a complete string by summing over latent classes | [Non-autoregressive string probabilities](lm/strings.qvr.md) |
| Sentences in a fixed vocabulary | Estimate smoothed probabilities from n-gram counts, or update the counts | [Sentence boundaries and unseen histories](lm/examples/counts.qvr.md) |
| Prefixes and successor IDs | Fit an Elman recurrent LM with learned embeddings and readout | [Recurrent state and training](lm/recurrent.qvr.md) |
| Raw text or a new domain corpus | Causal next-token prediction, random masked-token reconstruction, or encoder–decoder denoising | [Pretraining](lm/examples/pretraining.qvr.md) |
| Source–target pairs, instructions, or dialogues | Teacher forcing with target, completion, or assistant-only masks | [Supervision and token alignment](lm/examples/pretraining.qvr.md) |
| Paired preferences or binary acceptability labels | Bradley–Terry reward fitting, DPO, IPO, hinge preference loss, or KTO | [Preference judgments](lm/examples/feedback.qvr.md) |
| Sampled responses and human, model, or task rewards | REINFORCE, leave-one-out baselines, GRPO, or actor–critic PPO with generalized advantage estimation | [Sampling and updating a policy](lm/examples/feedback.qvr.md#sampling-responses-during-training) |
| Teacher predictions or generated examples | Temperature-scaled token distillation or supervised fitting to the teacher's text | [Learning from a teacher](lm/examples/feedback.qvr.md#learning-from-a-teacher) |
| A text whose words are to be compared with reading times or other word-level measures | Compute per-word surprisal and contextual entropy from next-token distributions | [Agreement across an intervening phrase](lm/examples/surprisal.qvr.md) |
| A differentiable criterion defined by the caller | Pass a scalar tensor and its trainable parameters through Quivers' gradient trainer | [Custom objectives](lm/objectives.qvr.md#fitting-a-scalar-criterion) |

The token-level rollout routines in the feedback example sample decoder-only
causal checkpoints. The whole-string reward trainer accepts any model that
can sample an outcome and differentiate its log probability, including a
conditional distribution for a fixed encoder input. For an experiment
with different sampling rules, the [objective functions](qvr_lm/objectives.py)
accept saved behavior scores, masks, and rewards directly. The tokenizer
and context window of a checkpoint determine which inputs it can represent.
Batch construction preserves the input sequence, so choose chunk boundaries
and lengths before fitting a corpus.

The structured-model tests also compare posterior counts and gradients with
explicit enumeration. A lexical expectation–maximization step holds the
transition or branching parameters fixed and updates the emission model
from those counts, as the [structured module](lm/structured.qvr.md)
describes.

## Verification

The package targets Quivers 0.88.0, verified on upstream `main` at
`a4d730f5dab0b41b6b09da778e885c94c8e7ece1`. To regenerate the package
lock with public-module checking, replay the build offline, and run the
literate examples and independent numerical checks, use the commands below.

```sh
python -m pip install -e '.[adapters,test]'
qvr lock --check
qvr fetch
qvr build --offline
qvr test .
python -m pytest -q checks
```

The Python checks create small GPT-2, BERT, and T5 checkpoints locally.
They compare Quivers' token losses with the corresponding Transformers
losses, fit the parameters, and compare predictions before and after a
checkpoint round trip. The preference and policy checks also test which
parameters receive gradients when a reference, teacher, or behavior
policy is held fixed.

## License

[MIT](LICENSE). The [release instructions](RELEASING.md) describe the checks
for publishing a QVR package version.
