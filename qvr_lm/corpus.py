"""Streaming corpora, tokenizer training, and token-budget batches."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain
import json
from math import isfinite
from pathlib import Path

from .batches import Batch, IGNORE


@dataclass(frozen=True)
class Document:
    """One text with a stable identifier and an optional grouping key.

    Attributes
    ----------
    id : str
        Nonempty identifier of the document.
    text : str
        The document text, which may be empty.
    group : str or None
        Nonempty key shared by documents that must fall in the same split, or
        `None` to use `id` for that purpose.

    Raises
    ------
    ValueError
        If `id` is not a nonempty string, `text` is not a string, or `group` is
        neither `None` nor a nonempty string.
    """

    id: str
    text: str
    group: str | None = None

    def __post_init__(self):
        """Validate the field types.

        Raises
        ------
        ValueError
            If `id` is not a nonempty string, `text` is not a string, or `group` is
            neither `None` nor a nonempty string.
        """
        if (
            not isinstance(self.id, str)
            or not self.id
            or not isinstance(self.text, str)
        ):
            raise ValueError("a document needs a nonempty string id and string text")
        if self.group is not None and (
            not isinstance(self.group, str) or not self.group
        ):
            raise ValueError("a document group must be a nonempty string")


def read_jsonl(paths: Iterable[str | Path]) -> Iterator[Document]:
    """Stream UTF-8 JSON Lines shards in the given order, one document per line.

    Each nonblank line is a JSON object with string fields `id` and `text` and
    an optional `group`. Blank lines are skipped.

    Parameters
    ----------
    paths : Iterable[str | Path]
        Shard files, read lazily in iteration order.

    Yields
    ------
    Document
        The record on each nonblank line.

    Raises
    ------
    ValueError
        If a line is not valid JSON, lacks a required field, or fails the
        `Document` validation. The message names the file and line number.
    """
    for path in map(Path, paths):
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    yield Document(record["id"], record["text"], record.get("group"))
                except (AttributeError, KeyError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"{path}:{number}: invalid corpus record"
                    ) from error


@dataclass(frozen=True)
class Split:
    """Assign each whole group to a split, independently of shard or row order.

    Attributes
    ----------
    validation : float
        Fraction of groups held out for validation.
    test : float
        Fraction of groups held out for testing.
    seed : int
        Value mixed into the hash so that different seeds give different
        assignments.

    Raises
    ------
    ValueError
        If a fraction is negative or nonfinite, the fractions sum to one or
        more, or `seed` is not an `int`.
    """

    validation: float = 0.1
    test: float = 0.1
    seed: int = 0

    def __post_init__(self):
        """Validate the held-out fractions and the seed.

        Raises
        ------
        ValueError
            If a fraction is negative or nonfinite, the fractions sum to one or
            more, or `seed` is not an `int`.
        """
        if (
            not all(
                isfinite(rate) and rate >= 0 for rate in (self.validation, self.test)
            )
            or self.validation + self.test >= 1
            or type(self.seed) is not int
        ):
            raise ValueError(
                "provide nonnegative held-out fractions summing to less than one and an integer seed"
            )

    def assign(self, document: Document) -> str:
        """Name the split of a document from a hash of its group.

        The key is the document's `group`, or its `id` when the group is absent or
        empty. The first eight bytes of the SHA-256 digest of the JSON encoding of
        `[seed, key]`, read as a big-endian integer `u`, select `"test"` when
        `u < test * 2**64`, `"validation"` when `u < (test + validation) * 2**64`,
        and `"train"` otherwise.

        Parameters
        ----------
        document : Document
            The document to place.

        Returns
        -------
        str
            One of `"train"`, `"validation"`, or `"test"`.
        """
        key = json.dumps([self.seed, document.group or document.id]).encode()
        draw = int.from_bytes(sha256(key).digest()[:8])
        if draw < int(self.test * 2**64):
            return "test"
        if draw < int((self.test + self.validation) * 2**64):
            return "validation"
        return "train"

    def select(self, documents: Iterable[Document], split: str) -> Iterator[Document]:
        """Filter a document stream down to one split.

        Parameters
        ----------
        documents : Iterable[Document]
            Documents to filter lazily.
        split : str
            One of `"train"`, `"validation"`, or `"test"`.

        Returns
        -------
        Iterator[Document]
            The documents assigned to `split`, in their original order.

        Raises
        ------
        ValueError
            If `split` is not one of the three split names.
        """
        if split not in {"train", "validation", "test"}:
            raise ValueError("choose train, validation, or test")
        return (document for document in documents if self.assign(document) == split)


def train_byte_bpe(texts: Iterable[str], *, vocab_size=8192, min_frequency=2):
    """Train a byte-level BPE tokenizer from an iterable of texts.

    The tokenizer starts from the full 256-symbol byte-level alphabet, adds no
    prefix space, and defines the special tokens `<pad>`, `<s>`, `</s>`, and
    `<unk>`.

    Parameters
    ----------
    texts : Iterable[str]
        Training texts, consumed in one pass.
    vocab_size : int, default 8192
        Target vocabulary size, at least the alphabet size plus four.
    min_frequency : int, default 2
        Smallest pair count eligible for a merge.

    Returns
    -------
    transformers.PreTrainedTokenizerFast
        The trained tokenizer with its special tokens registered.

    Raises
    ------
    ValueError
        If `vocab_size` is not an `int` large enough for every byte and the
        four special tokens, if `min_frequency` is not a positive `int`, or if
        `texts` is empty.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    special = dict(
        pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    )
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    if type(vocab_size) is not int or vocab_size < len(alphabet) + len(special):
        raise ValueError(
            "the vocabulary must fit all bytes and the four special tokens"
        )
    if type(min_frequency) is not int or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer")
    tokenizer = Tokenizer(models.BPE(unk_token=special["unk_token"]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        initial_alphabet=alphabet,
        special_tokens=list(special.values()),
        show_progress=False,
    )
    rows = iter(texts)
    try:
        first = next(rows)
    except StopIteration:
        raise ValueError("tokenizer training needs a nonempty corpus")
    tokenizer.train_from_iterator(chain((first,), rows), trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, **special)


@dataclass(frozen=True)
class CausalExample:
    """One tokenized document, with an optional mask over target positions.

    Attributes
    ----------
    tokens : tuple[int, ...]
        Nonempty sequence of nonnegative token IDs.
    supervise : tuple[bool, ...] or None
        One decision per token saying whether it may serve as a prediction
        target, or `None` to allow every token.

    Raises
    ------
    ValueError
        If `tokens` is empty or holds a value that is not a nonnegative `int`,
        or if `supervise` is given and does not hold one `bool` per token.
    """

    tokens: tuple[int, ...]
    supervise: tuple[bool, ...] | None = None

    def __post_init__(self):
        """Validate the token IDs and the supervision mask.

        Raises
        ------
        ValueError
            If `tokens` is empty or holds a value that is not a nonnegative `int`,
            or if `supervise` is given and does not hold one `bool` per token.
        """
        if not self.tokens or any(
            type(token) is not int or token < 0 for token in self.tokens
        ):
            raise ValueError("a document needs nonnegative integer token IDs")
        if self.supervise is not None and (
            len(self.supervise) != len(self.tokens)
            or any(type(flag) is not bool for flag in self.supervise)
        ):
            raise ValueError("provide a Boolean supervision decision for each token")


def encode_documents(
    documents: Iterable[Document], tokenizer
) -> Iterator[CausalExample]:
    """Tokenize each document with exactly one start and one stop position.

    The text is encoded without special tokens and then wrapped as
    `(BOS, *ids, EOS)`.

    Parameters
    ----------
    documents : Iterable[Document]
        Documents to encode lazily.
    tokenizer : transformers.PreTrainedTokenizerBase
        Tokenizer providing `encode`, `bos_token_id`, and `eos_token_id`.

    Yields
    ------
    CausalExample
        The wrapped token IDs of each document, with every position eligible
        for supervision.

    Raises
    ------
    ValueError
        If the tokenizer lacks a beginning-of-sequence or end-of-sequence ID.
        The error is raised when iteration starts.
    """
    start, stop = tokenizer.bos_token_id, tokenizer.eos_token_id
    if start is None or stop is None:
        raise ValueError("document encoding requires BOS and EOS token IDs")
    for document in documents:
        ids = tokenizer.encode(document.text, add_special_tokens=False)
        yield CausalExample((start, *ids, stop))


def pack_causal(
    examples: Iterable[CausalExample],
    *,
    max_length: int,
    token_budget: int,
    pad_id: int,
    overlap: int = 1,
) -> Iterator[Batch]:
    """Pack document windows into right-padded batches within a token budget.

    Each document is cut into windows of at most `max_length` tokens whose
    starts advance by `max_length - overlap`. Each window occupies its own
    attention row. Overlapping positions supply context only: a token is a
    target only in the earliest window that contains it, so each supervised
    target is counted at most once, and the first token of a document is
    never a target. Windows without any target are
    dropped. A batch is emitted as soon as one more row would push
    `rows * widest row` above `token_budget`. Labels are aligned with the
    inputs position by position, the next-token shift being left to the
    consumer.

    Parameters
    ----------
    examples : Iterable[CausalExample]
        Tokenized documents, consumed lazily.
    max_length : int
        Largest window length in tokens.
    token_budget : int
        Largest padded batch area, `rows * width`.
    pad_id : int
        Nonnegative ID written at padded input positions.
    overlap : int, default 1
        Number of context tokens shared by consecutive windows.

    Yields
    ------
    Batch
        Right-padded batches with labels set to `IGNORE` at context and
        unsupervised positions.

    Raises
    ------
    ValueError
        If an argument is not an `int`, if
        `1 <= overlap < max_length <= token_budget` fails, or if `pad_id` is
        negative. The error is raised when iteration starts.
    """
    if (
        any(
            type(value) is not int
            for value in (max_length, token_budget, pad_id, overlap)
        )
        or not 1 <= overlap < max_length <= token_budget
        or pad_id < 0
    ):
        raise ValueError(
            "require 1 <= overlap < max_length <= token_budget and a nonnegative pad_id"
        )
    inputs, labels, width = [], [], 0
    for example in examples:
        tokens = example.tokens
        previous_end = 1
        for start in range(0, len(tokens) - 1, max_length - overlap):
            end = min(start + max_length, len(tokens))
            targets = [
                tokens[i]
                if i >= previous_end
                and (example.supervise is None or example.supervise[i])
                else IGNORE
                for i in range(start, end)
            ]
            previous_end = end
            if any(target != IGNORE for target in targets):
                length = end - start
                if (len(inputs) + 1) * max(width, length) > token_budget:
                    yield Batch.from_rows(inputs, labels, pad_id)
                    inputs, labels, width = [], [], 0
                inputs.append(tokens[start:end])
                labels.append(targets)
                width = max(width, length)
            if end == len(tokens):
                break
    if inputs:
        yield Batch.from_rows(inputs, labels, pad_id)
