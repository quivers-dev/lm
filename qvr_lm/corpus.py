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
    id: str
    text: str
    group: str | None = None

    def __post_init__(self):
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
    """Stream UTF-8 shards in caller-specified order, one document per line."""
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
    """Assign an entire group to a split, independently of shard or row order."""

    validation: float = 0.1
    test: float = 0.1
    seed: int = 0

    def __post_init__(self):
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
        key = json.dumps([self.seed, document.group or document.id]).encode()
        draw = int.from_bytes(sha256(key).digest()[:8])
        if draw < int(self.test * 2**64):
            return "test"
        if draw < int((self.test + self.validation) * 2**64):
            return "validation"
        return "train"

    def select(self, documents: Iterable[Document], split: str) -> Iterator[Document]:
        if split not in {"train", "validation", "test"}:
            raise ValueError("choose train, validation, or test")
        return (document for document in documents if self.assign(document) == split)


def train_byte_bpe(texts: Iterable[str], *, vocab_size=8192, min_frequency=2):
    """Train byte-level BPE from an iterable and return a Transformers tokenizer."""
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
    """One tokenized document, with an optional mask over target positions."""

    tokens: tuple[int, ...]
    supervise: tuple[bool, ...] | None = None

    def __post_init__(self):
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
    """Tokenize each document with exactly one explicit start and stop position."""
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
    """Pack document windows into right-padded batches bounded by token_budget.

    Each window occupies an independent attention row. Overlapping positions
    provide context, while each supervised target is counted at most once.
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
