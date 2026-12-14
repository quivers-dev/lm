# Changelog

## 0.3.0

- Add `lm.surprisal` with surprisal profiles that include the stop decision, word surprisal from a segmentation, the word-boundary correction, and Shannon and Rényi entropy of a next-symbol distribution.
- Add `qvr_lm.surprisal` with `surprisal_profile`, `text_surprisals`, `renyi_entropy`, `whitespace_initial`, `SurprisalProfile`, and `TextSurprisal`.
- Add a literate example comparing agreeing and non-agreeing verbs across an intervening phrase.
- Type checkpoint and reward-model tokenizers as `PreTrainedTokenizerBase`.
- Document parameters, returns, and raised errors for every Python callable.
- State each module's definitions in LaTeX, link every citation to its DOI, and list references in one format per module and in `REFERENCES.md`.
