# Querying a checkpoint

A checkpoint pairs model weights with a tokenizer. A causal model can score
a continuation after *the child*, while a masked-token predictor can score
*slept* in *the child [MASK] soundly*. A QVR computation selects the
checkpoint at invocation,
as in the [story completion experiment](examples/query.qvr.md). The
[adaptation module](adaptation.qvr.md) also permits a change of weights
between two queries.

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

For a causal model the first string is the prompt. For an encoder–decoder
model it is the source sentence. In either case `log_probability` sums the
log probabilities of the target tokens. The separate `masked_log_probability` query takes a
sentence with one mask and a candidate for that position. Its score is
conditional on both sides of the mask.

Does multiplying these cloze probabilities across positions give the
probability of the sentence? Even when the conditionals agree with a
joint distribution at a fixed length, their normalized product can have
different conditionals. To assign probability across lengths, one also
needs a distribution on sentence length. [Torroba Hennigen and Kim
(2023, §2 and App. B)](https://aclanthology.org/2023.acl-short.99/)

For a translation pair, the encoder–decoder score answers how probable
the target is given the source. Sutskever, Vinyals, and Le obtain each
factor in this probability from a decoder conditioned on an encoding of
the source and the observed target prefix. This is also the conditioning
context when scoring a reference translation here, even if the decoder
would have selected a different first word when asked to generate one.
[Sutskever et al. (2014, §2)](https://papers.nips.cc/paper/5346-sequence-to-sequence-learning-with-neural-networks.pdf)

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

`complete` returns the decoded continuation of a prompt or the decoder's
output for a source sentence. The limit counts generated tokens. The
masked-model operation returns the most probable token at the gap.

For a causal checkpoint, `terminated_encoding(text)` tokenizes the text
without special tokens, starts from the tokenizer's beginning-of-sequence
token, and includes the probability of stopping after the final token.
If the decoder has several stop IDs, their probabilities at the final
position add. When distinct token strings decode to the same text, this
query scores the encoding selected by the tokenizer.

For instance, a tokenizer might encode *cats* as a single vocabulary item
while also permitting *cat* followed by *s* to decode to the same text.
The probability of the text includes both paths. SentencePiece illustrates
this distinction by sampling several segmentations of the same normalized
input while preserving enough information in each to recover that input.
[Kudo and Richardson (2018, §§3.1, 3.6)](https://aclanthology.org/D18-2012/)
