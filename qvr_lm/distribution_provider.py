"""QVR runtime for installed whole-string model factories."""

from copy import deepcopy
from importlib.metadata import entry_points
from math import isfinite

import torch

from .distributions import (
    FiniteLanguageModel,
    Preference,
    _log_mass,
    fit_preferences,
    fit_strings,
)
from .provider import bind_calls


class DistributionProvider:
    name = "lm_distribution"

    def __init__(self, model, *, learning_rate=1e-3, reference=None):
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        self.model = model
        self.reference = reference
        self.learning_rate = learning_rate
        self.optimizer = None

    def validator_for(self, type_):
        return None

    def _optimizer(self):
        if self.optimizer is None:
            params = [p for p in self.model.parameters() if p.requires_grad]
            if not params:
                raise ValueError("model has no trainable parameters")
            self.optimizer = torch.optim.AdamW(
                params, lr=self.learning_rate, weight_decay=0.0
            )
        return self.optimizer

    def attach(self, module, attachments):
        @torch.no_grad()
        def score(word):
            mass = _log_mass(self.model, word)
            return (False, 0.0) if mass.isneginf() else (True, mass.item())

        @torch.no_grad()
        def sample(seed):
            device = "cpu"
            if isinstance(self.model, torch.nn.Module):
                parameter = next(self.model.parameters(), None)
                if parameter is not None:
                    device = parameter.device
            generator = torch.Generator(device=device).manual_seed(seed)
            return self.model.sample(generator=generator)

        def observe(word):
            return fit_strings(self.model, [[word]], optimizer=self._optimizer())[0]

        def prefer(chosen, rejected):
            if self.reference is None:
                self.reference = deepcopy(self.model).eval()
            return fit_preferences(
                self.model,
                self.reference,
                [[Preference(chosen, rejected)]],
                optimizer=self._optimizer(),
            )[0]

        calls = {
            "lm_distribution_score": {"lookup": score},
            "lm_distribution_draw": {"draw": sample},
            "lm_distribution_update": {"observe": observe, "prefer": prefer},
        }
        owners = dict.fromkeys(calls, "lm.runtime")
        bind_calls(module, attachments, calls, owners, {"lm_distribution_update"})


def from_options(options):
    """Load a model from the qvr_lm.distributions Python entry-point group."""
    if extra := set(options) - {"model", "options", "learning_rate"}:
        raise ValueError(f"unknown whole-string runtime options: {sorted(extra)}")
    name = options.get("model")
    settings = options.get("options", {})
    if not isinstance(settings, dict):
        raise ValueError("model options must be a mapping")
    if name == "lexicon":
        words = settings.get("words")
        if (
            set(settings) != {"words"}
            or not isinstance(words, list)
            or not all(isinstance(w, str) for w in words)
        ):
            raise ValueError("lexicon expects a list of distinct text strings in words")
        model = FiniteLanguageModel(words)
    else:
        matches = list(entry_points(group="qvr_lm.distributions", name=name))
        if not isinstance(name, str) or len(matches) != 1:
            raise ValueError(
                f"expected one installed qvr_lm.distributions entry point named {name!r}"
            )
        model = matches[0].load()(**settings)
    return DistributionProvider(model, learning_rate=options.get("learning_rate", 1e-3))
