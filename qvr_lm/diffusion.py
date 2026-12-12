"""Absorbing-mask diffusion over a learned distribution of finite string lengths."""

from math import log, log1p

import torch
from torch import nn

from .objectives import optimize


class MaskDiffusionLM(nn.Module):
    """A length law and a reverse chain which reveals tokens at masked positions.

    denoiser(tokens, t) returns (length, vocabulary) logits for the clean
    symbols. Ordinary IDs are 0..vocabulary-1; vocabulary is the mask ID.
    betas are forward probabilities of masking a surviving symbol.
    """

    def __init__(
        self, denoiser, vocabulary, max_length, betas, *, exact_budget=100_000
    ):
        super().__init__()
        if (
            type(vocabulary) is not int
            or vocabulary < 1
            or type(max_length) is not int
            or max_length < 0
        ):
            raise ValueError(
                "expected a positive vocabulary and a nonnegative maximum length"
            )
        if type(exact_budget) is not int or exact_budget < 1:
            raise ValueError("exact_budget must be a positive integer")
        rates = tuple(float(b) for b in betas)
        if not rates or rates[-1] != 1.0 or any(not 0 < b < 1 for b in rates[:-1]):
            raise ValueError("use 0 < beta < 1 before a final beta of one")
        self.denoiser = denoiser
        self.vocabulary = vocabulary
        self.max_length = max_length
        self.exact_budget = exact_budget
        self.length_logits = nn.Parameter(torch.zeros(max_length + 1))
        self.survival = [1.0]
        self.reveal = [0.0]
        for t, beta in enumerate(rates, 1):
            previous = self.survival[-1]
            surviving = previous * (1.0 - beta)
            mask_prob = 1.0 - surviving
            if mask_prob == 0.0:
                raise ValueError("masking rate is below floating-point resolution")
            self.survival.append(surviving)
            self.reveal.append(1.0 if t == 1 else previous * beta / mask_prob)
        self.steps = len(rates)

    def _inputs(self, word):
        word = tuple(word)
        if any(type(i) is not int or not 0 <= i < self.vocabulary for i in word):
            raise ValueError("a string contains only ordinary token IDs")
        return self.length_logits.new_tensor(word, dtype=torch.long)

    def _predictions(self, tokens, t):
        logits = self.denoiser(tokens, t)
        if (
            logits.shape != (len(tokens), self.vocabulary)
            or not logits.is_floating_point()
        ):
            raise ValueError(
                "denoiser must return a floating (length, vocabulary) tensor"
            )
        if not logits.isfinite().all():
            raise ValueError("denoiser logits must be finite")
        return logits.log_softmax(-1)

    @torch.no_grad()
    def sample(self, *, generator=None):
        length = torch.multinomial(
            self.length_logits.softmax(0), 1, generator=generator
        ).item()
        tokens = self.length_logits.new_full(
            (length,), self.vocabulary, dtype=torch.long
        )
        for t in reversed(range(1, self.steps + 1)):
            mask = tokens == self.vocabulary
            if not mask.any():
                break
            reveal = (
                torch.rand(length, generator=generator, device=tokens.device)
                < self.reveal[t]
            )
            selected = mask & reveal
            if selected.any():
                probabilities = self._predictions(tokens, t)[selected].exp()
                tokens[selected] = torch.multinomial(
                    probabilities, 1, generator=generator
                ).squeeze(1)
        return tuple(tokens.tolist())

    def log_mass(self, word):
        """Exact inside sum over reveal histories for short strings."""
        target = self._inputs(word)
        length = len(target)
        lengths = self.length_logits.log_softmax(0)
        if length > self.max_length:
            return lengths.new_full((), -torch.inf)
        if not length:
            return lengths[0]
        if self.steps > 1 and self.steps * 3**length > self.exact_budget:
            raise ValueError(
                "exact path sum exceeds exact_budget; use variational_loss for training"
            )
        complete = (1 << length) - 1
        current = {0: lengths[length]}
        for t in reversed(range(1, self.steps + 1)):
            following = {}
            reveal = self.reveal[t]
            for visible, previous_mass in current.items():
                missing = complete ^ visible
                if not missing or reveal == 0:
                    self._add(following, visible, previous_mass)
                    continue
                positions = [j for j in range(length) if missing & (1 << j)]
                noisy = target.clone()
                noisy[positions] = self.vocabulary
                predicted = (
                    self._predictions(noisy, t).gather(1, target[:, None]).squeeze(1)
                )
                if reveal == 1.0:
                    self._add(
                        following, complete, previous_mass + predicted[positions].sum()
                    )
                    continue
                newly_visible = missing
                while True:
                    chosen = [j for j in positions if newly_visible & (1 << j)]
                    transition = len(chosen) * log(reveal) + (
                        len(positions) - len(chosen)
                    ) * log1p(-reveal)
                    mass = previous_mass + transition + predicted[chosen].sum()
                    self._add(following, visible | newly_visible, mass)
                    if not newly_visible:
                        break
                    newly_visible = (newly_visible - 1) & missing
            current = following
        return current[complete]

    @staticmethod
    def _add(chart, state, value):
        chart[state] = (
            value if state not in chart else torch.logaddexp(chart[state], value)
        )

    def variational_loss(self, words, *, generator=None):
        """Unbiased estimate of the negative ELBO using one uniform time per word."""
        losses = []
        for word in words:
            target = self._inputs(word)
            if len(target) > self.max_length:
                raise ValueError("observed length is outside the model's support")
            loss = -self.length_logits.log_softmax(0)[len(target)]
            t = torch.randint(
                1, self.steps + 1, (), generator=generator, device=target.device
            ).item()
            masked = (
                torch.rand(len(target), generator=generator, device=target.device)
                >= self.survival[t]
            )
            if masked.any():
                noisy = target.masked_fill(masked, self.vocabulary)
                predictions = self._predictions(noisy, t)[masked]
                selected = predictions.gather(1, target[masked, None]).sum()
                loss = loss - self.steps * self.reveal[t] * selected
            losses.append(loss)
        if not losses:
            raise ValueError("expected at least one string")
        return torch.stack(losses).mean()

    def fit(self, batches, *, generator=None, **optimizer_options):
        return optimize(
            self,
            batches,
            lambda model, words: model.variational_loss(words, generator=generator),
            **optimizer_options,
        )
