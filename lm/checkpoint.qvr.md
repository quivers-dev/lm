# Querying a checkpoint

A *checkpoint* pairs the weights of a trained network with the tokenizer
that maps text to the token IDs the network was trained on. Three kinds
of checkpoint answer three different questions. A causal model can say
how probable *slept* is after *the child*. An encoder–decoder model can
say how probable a translation is given its source. A masked-token
predictor can say how probable *slept* is in *the child [MASK] soundly*.
Only the first two are probabilities of strings, and treating the third
as one is a common source of error.

This module declares the
[effects](https://quivers.dev/reference/qvr/effects-and-handlers/) through
which a QVR program asks these questions and exports one operation for
each. The checkpoint itself is selected when the program is invoked, as
in the [story completion experiment](examples/query.qvr.md), so the same
program can be run against different weights. We describe the scoring
operations, the status of masked-token scores, the generation
operations, and then the relation between a token string and the text it
decodes to.

## Scoring

Let $\mathrm{enc}$ be the tokenizer's encoding function. For a context
$c$ and a continuation $y$ with $\mathrm{enc}(y)=(y_1,\ldots,y_m)$,
{qvr:ref}`log_probability` returns the teacher-forced sum

$$\log p(y\mid c)=\sum_{t=1}^{m}\log p\bigl(y_t\mid c,\,y_{<t}\bigr)$$

in nats. For a causal model, $c$ is the prompt and the conditioning
context at step $t$ is the prompt's tokens followed by $y_{<t}$. For an
encoder–decoder model, $c$ is the source, read by the encoder, and
$y_{<t}$ is the decoder's own prefix
([Sutskever et al., 2014](https://doi.org/10.48550/arXiv.1409.3215)). In either case the score is
the probability that the continuation *begins* with $y$ under its target
encoding, a [prefix probability](autoregressive.qvr.md), unless that
encoding ends with the end-of-sequence token.

{qvr:ref}`terminated_encoding` scores a complete causal string. It
encodes the text without special tokens, starts from the tokenizer's
beginning-of-sequence token, and adds the log probability of stopping
after the last token. If the model has several stop IDs, their
probabilities at the final position add:

$$\log p(\mathrm{enc}(y))=\sum_{t=1}^{m}\log p(y_t\mid y_{<t})+\log\sum_{e\in\mathrm{stops}}p(e\mid y).$$

```qvr
effect ConditionalScore
    evaluate : String * String -> Real
    evaluate_mask : String * String -> Real
    terminate : String -> Real
instance scoring : ConditionalScore
handler lm_score_checkpoint for ConditionalScore : Real -> Real [coverage=total, implementation=foreign]
    evaluate resumes 1
    evaluate_mask resumes 1
    terminate resumes 1

export define log_probability(context : String, continuation : String) : Real !{} =
    handle scoring with lm_score_checkpoint in
        perform scoring.evaluate(context, continuation)

export define terminated_encoding(text : String) : Real !{} =
    handle scoring with lm_score_checkpoint in
        perform scoring.terminate(text)

export define masked_log_probability(sentence : String, candidate : String) : Real !{} =
    handle scoring with lm_score_checkpoint in
        perform scoring.evaluate_mask(sentence, candidate)
```

When a reference translation is scored, each factor conditions on the
*reference* prefix, even where the decoder would have chosen a different
word had it been generating. The score thus answers how probable the
target is given the source, not how close it is to the decoder's
preferred output.

## What a masked-token score is not

{qvr:ref}`masked_log_probability` takes a sentence with one mask and a
candidate for that position, and returns
$\log p(x_i=v\mid x_{\setminus i})$, a conditional on both sides of the
gap. Does multiplying these cloze probabilities across positions give
the probability of the sentence? It does not, for two reasons. First, a
set of conditionals $\{p(x_i\mid x_{\setminus i})\}$ produced by a network
need not be the conditionals of any joint distribution, and even when
they are, their normalized product generally has different conditionals
([Torroba Hennigen and Kim, 2023](https://doi.org/10.18653/v1/2023.acl-short.99)). Second, the
conditionals are defined at a fixed length and say nothing about how
probable that length is.

The package thus reports masked-token scores under a separate name and a
separate unit in [evaluation](evaluation.qvr.md). To obtain a language
model from a masked predictor, the [mask diffusion
module](diffusion.qvr.md) supplies the missing ingredients: a length
distribution and an order of revelation.

## Generating

{qvr:ref}`complete` returns the decoded greedy continuation of a prompt,
or the decoder's greedy output for a source sentence, with a limit on the
number of generated tokens. At each step it selects
$\arg\max_v p(v\mid c,y_{<t})$. The result is thus a single
high-probability string, not a sample from $p(\cdot\mid c)$, and it need
not be the most probable string. {qvr:ref}`fill_mask` returns the most
probable token at the gap of a masked sentence.

```qvr
effect TextPrediction
    generate_text : String * Int -> String
    fill_gap : String -> String
instance prediction : TextPrediction
handler lm_text_checkpoint for TextPrediction : String -> String [coverage=total, implementation=foreign]
    generate_text resumes 1
    fill_gap resumes 1

export define complete(prompt : String, limit : Int) : String !{} =
    handle prediction with lm_text_checkpoint in
        perform prediction.generate_text(prompt, limit)

export define fill_mask(sentence : String) : String !{} =
    handle prediction with lm_text_checkpoint in
        perform prediction.fill_gap(sentence)
```

## Text and its encodings

The operations above score token strings. A text can have more than one.
A tokenizer might encode *cats* as a single vocabulary item while
*cat* followed by *s* decodes to the same text. Writing
$\mathrm{dec}$ for the decoding function, the probability of a text $y$
under the model is the sum over every token string that decodes to it,

$$p_{\mathrm{text}}(y)=\sum_{s\,:\,\mathrm{dec}(s)=y}p(s),$$

whereas {qvr:ref}`terminated_encoding` returns the single term
$p(\mathrm{enc}(y))$ for the encoding the tokenizer selects. SentencePiece
makes the distinction concrete by sampling several segmentations of the
same normalized input, each of which decodes to that input
([Kudo and Richardson, 2018](https://doi.org/10.18653/v1/D18-2012)). While the canonical encoding
may carry most of the mass for a model trained on canonically
encoded text, the two quantities are not equal, and
[`lm.distribution.event`](distribution.qvr.md) computes the sum when the
alternative encodings can be listed.

The Python class `Checkpoint` in [`qvr_lm.model`](../qvr_lm/model.py)
provides the same queries as tensors, and `as_distribution` exposes a
checkpoint as a [next-symbol model](autoregressive.qvr.md) to which the
[surprisal functions](surprisal.qvr.md) and the
[whole-string estimators](distribution.qvr.md#fitting-a-user-defined-distribution)
apply. The [adaptation module](adaptation.qvr.md) lets the weights change
between two queries.

## References

- Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 66–71. [doi:10.18653/v1/D18-2012](https://doi.org/10.18653/v1/D18-2012)
- Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. In *Advances in Neural Information Processing Systems 27*. [doi:10.48550/arXiv.1409.3215](https://doi.org/10.48550/arXiv.1409.3215)
- Torroba Hennigen, L., & Kim, Y. (2023). Deriving language models from masked language models. In *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, 1149–1159. [doi:10.18653/v1/2023.acl-short.99](https://doi.org/10.18653/v1/2023.acl-short.99)
