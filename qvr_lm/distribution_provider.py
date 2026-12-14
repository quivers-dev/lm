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
    """Quivers runtime provider backed by one whole-string model.

    Parameters
    ----------
    model : StringScorer and StringSampler
        A model with `log_mass(word)` and `sample(generator=...)`. Updates
        additionally require a `torch.nn.Module` with trainable parameters.
    learning_rate : float, default 1e-3
        Learning rate of the AdamW optimizer created on the first update.
    reference : StringScorer or None, default None
        Fixed reference for preference updates. `None` takes a frozen copy of
        the model at the first preference update.

    Attributes
    ----------
    name : str
        Provider name, `"lm_distribution"`.
    model : StringScorer and StringSampler
        The wrapped model.
    reference : StringScorer or None
        The preference reference, once set.
    learning_rate : float
        Learning rate for the lazily created optimizer.
    optimizer : torch.optim.Optimizer or None
        The optimizer shared by all updates, once created.

    Raises
    ------
    ValueError
        If `learning_rate` is not finite and positive.
    """

    name = "lm_distribution"

    def __init__(self, model, *, learning_rate=1e-3, reference=None):
        """Store the model and the update settings.

        Parameters
        ----------
        model : StringScorer and StringSampler
            The whole-string model to expose.
        learning_rate : float, default 1e-3
            Learning rate of the optimizer created on the first update.
        reference : StringScorer or None, default None
            Fixed reference for preference updates.

        Raises
        ------
        ValueError
            If `learning_rate` is not finite and positive.
        """
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        self.model = model
        self.reference = reference
        self.learning_rate = learning_rate
        self.optimizer = None

    def validator_for(self, type_):
        """Decline to provide a validator for any type.

        Parameters
        ----------
        type_ : quivers type
            The runtime type a validator is requested for. Unused.

        Returns
        -------
        None
            Always, leaving validation to the core runtime.
        """
        return None

    def _optimizer(self):
        """Return the shared optimizer, creating it on first use.

        Returns
        -------
        torch.optim.Optimizer
            AdamW without weight decay over the model's trainable parameters.

        Raises
        ------
        ValueError
            If the model has no trainable parameters.
        """
        if self.optimizer is None:
            params = [p for p in self.model.parameters() if p.requires_grad]
            if not params:
                raise ValueError("model has no trainable parameters")
            self.optimizer = torch.optim.AdamW(
                params, lr=self.learning_rate, weight_decay=0.0
            )
        return self.optimizer

    def attach(self, module, attachments):
        """Bind the whole-string handlers of a module to this model.

        The handler `lm_distribution_score` gets the operation `lookup`,
        `lm_distribution_draw` gets `draw`, and the stateful
        `lm_distribution_update` gets `observe` and `prefer`.

        Parameters
        ----------
        module : quivers core module
            The loaded program whose handlers are bound.
        attachments : quivers runtime attachments
            Registry that receives the bound handlers.
        """

        @torch.no_grad()
        def score(word):
            """Look up the log probability of a string without gradients.

            Parameters
            ----------
            word : Hashable
                A complete string in the model's representation.

            Returns
            -------
            tuple[bool, float]
                `(True, log probability in nats)` when the string has positive
                probability, and `(False, 0.0)` otherwise.

            Raises
            ------
            TypeError
                If the model's `log_mass` does not return a scalar floating tensor.
            ValueError
                If the returned value is NaN or exceeds zero by more than `1e-5`.
            """
            mass = _log_mass(self.model, word)
            return (False, 0.0) if mass.isneginf() else (True, mass.item())

        @torch.no_grad()
        def sample(seed):
            """Draw one string from a freshly seeded generator.

            The generator lives on the device of the model's first parameter, or on
            the CPU when the model is not a module or has no parameters.

            Parameters
            ----------
            seed : int
                Seed for the generator.

            Returns
            -------
            Word
                One string drawn by the model's `sample` method.
            """
            device = "cpu"
            if isinstance(self.model, torch.nn.Module):
                parameter = next(self.model.parameters(), None)
                if parameter is not None:
                    device = parameter.device
            generator = torch.Generator(device=device).manual_seed(seed)
            return self.model.sample(generator=generator)

        def observe(word):
            """Take one maximum-likelihood step on a single observed string.

            Parameters
            ----------
            word : Hashable
                The observed string.

            Returns
            -------
            float
                The value reported by the SVI driver for the step.

            Raises
            ------
            ValueError
                If the model has no trainable parameters or assigns the string zero
                probability.
            """
            return fit_strings(self.model, [[word]], optimizer=self._optimizer())[0]

        def prefer(chosen, rejected):
            """Take one DPO step on a single preference.

            The reference is a frozen copy of the model made at the first call unless
            one was supplied to the constructor.

            Parameters
            ----------
            chosen : Hashable
                The preferred string.
            rejected : Hashable
                The other string.

            Returns
            -------
            float
                The value reported by the SVI driver for the step.

            Raises
            ------
            ValueError
                If the model has no trainable parameters, shares parameters with the
                reference, or either model assigns a compared string zero probability.
            """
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
    """Build a provider from runtime options.

    The model named `"lexicon"` is a `FiniteLanguageModel` over the strings in
    `options["options"]["words"]`. Any other name selects the factory
    registered under that name in the `qvr_lm.distributions` entry-point
    group, called with the model options as keyword arguments.

    Parameters
    ----------
    options : dict
        Mapping with the keys `model` (name), `options` (a mapping of model
        settings, default empty), and `learning_rate` (default `1e-3`).

    Returns
    -------
    DistributionProvider
        Provider wrapping the constructed model.

    Raises
    ------
    ValueError
        If an unknown key is present, the model options are not a mapping, the
        lexicon settings are not exactly a list of strings under `words`, the
        name does not match exactly one installed entry point, or the learning
        rate is invalid.
    """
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
