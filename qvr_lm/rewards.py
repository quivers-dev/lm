"""Scalar rewards for paired prompt–response data."""

from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from .objectives import pairwise_reward_loss


@dataclass
class RewardModel:
    """A sequence classifier with one output, read as a scalar reward.

    Attributes
    ----------
    model : torch.nn.Module
        A Transformers sequence-classification model with a single label.
    tokenizer : transformers.PreTrainedTokenizerBase
        The tokenizer matching the model.
    """

    model: torch.nn.Module
    tokenizer: PreTrainedTokenizerBase

    @classmethod
    def from_pretrained(
        cls, source, *, revision=None, local_files_only=False, **kwargs
    ):
        """Load a scalar reward head or initialize one on a backbone checkpoint.

        Parameters
        ----------
        source : str or os.PathLike
            Local checkpoint directory or Hub repository name.
        revision : str or None, default None
            Branch, tag, or commit, applied to both the model and the tokenizer.
        local_files_only : bool, default False
            Whether to forbid network access.
        **kwargs
            Further keyword arguments for the model's `from_pretrained` only.

        Returns
        -------
        RewardModel
            Model with `num_labels=1` and its tokenizer.
        """
        opts = dict(revision=revision, local_files_only=local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(source, **opts)
        model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=1, **opts, **kwargs
        )
        return cls(model, tokenizer)

    def scores(self, prompts, responses):
        """Compute one reward per prompt-response pair.

        Each pair is encoded as two segments with the tokenizer's separator
        convention. When the tokenizer or the model configuration defines no
        padding token, pairs are scored one at a time so that no padding is
        needed. Gradients flow to the scores.

        Parameters
        ----------
        prompts : str or Sequence[str]
            Prompts. A single string is a batch of one.
        responses : str or Sequence[str]
            One response per prompt.

        Returns
        -------
        torch.Tensor
            Rewards of shape `[len(prompts)]`.

        Raises
        ------
        ValueError
            If there is no prompt, the numbers of prompts and responses differ, or
            the model does not produce exactly one logit per pair.
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        if isinstance(responses, str):
            responses = [responses]
        if not prompts or len(prompts) != len(responses):
            raise ValueError("provide one response per prompt")
        device = self.model.get_input_embeddings().weight.device
        # Some decoder-only checkpoints define no padding token or pooling index.
        if (
            self.tokenizer.pad_token_id is None
            or self.model.config.pad_token_id is None
        ):
            if len(prompts) > 1:
                return torch.cat(
                    [
                        self.scores([p], [r])
                        for p, r in zip(prompts, responses, strict=True)
                    ]
                )
        inputs = self.tokenizer(
            prompts, text_pair=responses, padding=len(prompts) > 1, return_tensors="pt"
        ).to(device)
        logits = self.model(**inputs).logits
        if logits.shape != (len(prompts), 1):
            raise ValueError("the reward model must produce one scalar per response")
        return logits[:, 0]

    def loss(self, prompts, chosen, rejected):
        """Compute the Bradley-Terry loss of preferring one response to another.

        Parameters
        ----------
        prompts : str or Sequence[str]
            Prompts shared by both responses.
        chosen : str or Sequence[str]
            The preferred response to each prompt.
        rejected : str or Sequence[str]
            The other response to each prompt.

        Returns
        -------
        torch.Tensor
            Scalar mean of `softplus(r_rejected - r_chosen)` over pairs.

        Raises
        ------
        ValueError
            If the inputs are misaligned or the model does not produce one scalar
            per pair.
        """
        return pairwise_reward_loss(
            self.scores(prompts, chosen), self.scores(prompts, rejected)
        )
