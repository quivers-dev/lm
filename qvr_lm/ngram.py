"""Modified Kneser–Ney estimation and ARPA backoff scoring."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, inf, isfinite, log, log10
from pathlib import Path
import re

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
DEFAULT_DISCOUNTS = (0.5, 1.0, 1.5)
_SECTION = re.compile(r"\\([1-9][0-9]*)-grams:")
_COUNT = re.compile(r"ngram\s+([1-9][0-9]*)\s*=\s*([0-9]+)")


def _tokens(sentence):
    words = tuple(sentence.split() if isinstance(sentence, str) else sentence)
    for word in words:
        if (
            not isinstance(word, str)
            or not word
            or any(character.isspace() for character in word)
            or word in {BOS, EOS}
        ):
            raise ValueError(
                "provide nonempty tokens without whitespace or sentence markers"
            )
    return words


@dataclass
class BackoffNGram:
    """An ARPA table with base-10 scores and a natural-log string interface."""

    order: int
    probabilities: dict[tuple[str, ...], float]
    backoffs: dict[tuple[str, ...], float]

    def _lookup(self, history, word):
        total = 0.0
        for length in range(min(len(history), self.order - 1), -1, -1):
            context = history[-length:] if length else ()
            gram = (*context, word)
            if gram in self.probabilities:
                return total + self.probabilities[gram], len(gram)
            total += self.backoffs.get(context, 0.0)
        # KenLM's default for an ARPA file with no explicit unknown unigram.
        return total - 100.0, 1

    def token_scores(self, sentence, *, bos=True, eos=True):
        """Return (log10 probability, matched order, out-of-vocabulary) per token."""
        words = _tokens(sentence)
        if (bos and (BOS,) not in self.probabilities) or (
            eos and (EOS,) not in self.probabilities
        ):
            raise ValueError("the ARPA model lacks a requested sentence boundary")
        history = (BOS,) if bos else ()
        scores = []
        for word in (*words, EOS) if eos else words:
            unknown = word == UNK or (word,) not in self.probabilities
            mapped = UNK if unknown else word
            probability, order = self._lookup(history, mapped)
            scores.append((probability, order, unknown))
            history = (*history, mapped)[-self.order + 1 :] if self.order > 1 else ()
        return scores

    def score(self, sentence, *, bos=True, eos=True) -> float:
        """Return sentence or fragment log probability in base 10, as KenLM does."""
        return fsum(p for p, _, _ in self.token_scores(sentence, bos=bos, eos=eos))

    def log_mass(self, sentence) -> float:
        """Return the log probability of a complete sentence in nats."""
        return self.score(sentence) * log(10)

    @classmethod
    def read_arpa(cls, path: str | Path):
        """Read a text ARPA file, checking its section counts and score fields."""
        with Path(path).open(encoding="utf-8") as stream:
            return cls.from_arpa(stream)

    @classmethod
    def from_arpa(cls, lines: Iterable[str]):
        counts, observed, probabilities, backoffs = {}, Counter(), {}, {}
        section, data, ended = 0, False, False
        for number, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                if ended:
                    raise ValueError("content after the end marker")
                if line == "\\data\\" and not data:
                    data = True
                elif data and not section and (match := _COUNT.fullmatch(line)):
                    order, count = map(int, match.groups())
                    if order != len(counts) + 1:
                        raise ValueError("orders must be consecutive")
                    counts[order] = count
                elif data and (match := _SECTION.fullmatch(line)):
                    order = int(match[1])
                    if order != section + 1 or order not in counts:
                        raise ValueError("unexpected n-gram section")
                    section = order
                elif line == "\\end\\" and section:
                    ended = True
                elif section:
                    fields = line.split()
                    if len(fields) not in {section + 1, section + 2}:
                        raise ValueError("wrong number of fields")
                    gram = tuple(fields[1 : section + 1])
                    probability = float(fields[0])
                    if gram in probabilities or not -inf <= probability <= 0:
                        raise ValueError("duplicate n-gram or invalid log probability")
                    probabilities[gram] = probability
                    observed[section] += 1
                    if len(fields) == section + 2:
                        weight = float(fields[-1])
                        if not isfinite(weight):
                            raise ValueError("invalid backoff weight")
                        if section < len(counts):
                            backoffs[gram] = weight
                        elif weight != 0:
                            raise ValueError(
                                "highest-order entries cannot have backoff weights"
                            )
                elif data:
                    raise ValueError("expected an n-gram count or section")
                # KenLM may place estimation comments before the data marker.
            except ValueError as error:
                raise ValueError(f"ARPA line {number}: {error}") from error
        if not ended or section != len(counts) or observed != Counter(counts):
            raise ValueError("ARPA section sizes do not match the header")
        if not counts[1]:
            raise ValueError("an ARPA model needs at least one unigram")
        if any(
            (token,) not in probabilities for gram in probabilities for token in gram
        ):
            raise ValueError("each token in a higher-order entry needs a unigram")
        return cls(section, probabilities, backoffs)

    def write_arpa(self, path: str | Path):
        with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
            stream.writelines(self.arpa_lines())

    def arpa_lines(self):
        """Yield ARPA lines with tab-separated fields for KenLM compatibility."""
        orders = [[] for _ in range(self.order)]
        for gram in self.probabilities:
            orders[len(gram) - 1].append(gram)
        yield "\\data\\\n"
        for order, grams in enumerate(orders, 1):
            yield f"ngram {order}={len(grams)}\n"
        for order, grams in enumerate(orders, 1):
            yield f"\n\\{order}-grams:\n"
            for gram in sorted(grams):
                probability = self.probabilities[gram]
                weight = self.backoffs.get(gram)
                line = f"{probability:.17g}\t{' '.join(gram)}"
                if weight is not None:
                    line += f"\t{weight:.17g}"
                yield line + "\n"
        yield "\n\\end\\\n"


def _discounts(counts, fallback):
    buckets = Counter(counts.values())
    n1, n2, n3, n4 = (buckets[k] for k in range(1, 5))
    if not (n1 and n2 and n3 and n4):
        return fallback
    y = n1 / (n1 + 2 * n2)
    estimates = (1 - 2 * y * n2 / n1, 2 - 3 * y * n3 / n2, 3 - 4 * y * n4 / n3)
    return (
        estimates
        if all(0 < value < k for k, value in enumerate(estimates, 1))
        else fallback
    )


def fit_kneser_ney(
    sentences: Iterable[str | Iterable[str]],
    *,
    order: int = 3,
    fallback_discounts=DEFAULT_DISCOUNTS,
) -> BackoffNGram:
    """Fit interpolated modified Kneser–Ney from a single pass over sentences."""
    if type(order) is not int or order < 1:
        raise ValueError("order must be a positive integer")
    fallback = tuple(fallback_discounts)
    if len(fallback) != 3 or any(
        not 0 < value < k for k, value in enumerate(fallback, 1)
    ):
        raise ValueError("provide discounts in (0, 1), (0, 2), and (0, 3)")
    raw = [Counter() for _ in range(order)]
    for sentence in sentences:
        words = (BOS, *_tokens(sentence), EOS)
        for end in range(2, len(words) + 1):
            for width in range(1, min(order, end) + 1):
                raw[width - 1][words[end - width : end]] += 1
    if not raw[0]:
        raise ValueError("provide at least one sentence")

    probabilities, backoffs = {(BOS,): -99.0}, {}
    model = BackoffNGram(order, probabilities, backoffs)
    uniform = 1 / len(set(raw[0]) | {(UNK,)})
    for i, observed in enumerate(raw):
        if i == order - 1:
            counts = observed
        else:
            counts = Counter(gram[1:] for gram in raw[i + 1])
            counts.update(
                {gram: count for gram, count in observed.items() if gram[0] == BOS}
            )
        d = _discounts(counts, fallback)
        totals, removed = Counter(), Counter()
        for gram, count in counts.items():
            totals[gram[:-1]] += count
            removed[gram[:-1]] += d[min(3, count) - 1]
        weights = {
            history: removed[history] / total for history, total in totals.items()
        }
        for gram, count in counts.items():
            history, word = gram[:-1], gram[-1]
            lower = 10 ** model._lookup(history[1:], word)[0] if i else uniform
            probability = (count - d[min(3, count) - 1]) / totals[history]
            probability += weights[history] * lower
            probabilities[gram] = log10(min(1.0, probability))
        for history, weight in weights.items():
            if history:
                backoffs[history] = log10(weight)
            elif (UNK,) not in probabilities:
                probabilities[UNK,] = log10(weight * uniform)
    return model
