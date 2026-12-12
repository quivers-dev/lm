"""Scalar rewards for paired prompt–response data."""

from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .objectives import pairwise_reward_loss


@dataclass
class RewardModel:
    model: torch.nn.Module
    tokenizer: object

    @classmethod
    def from_pretrained(
        cls, source, *, revision=None, local_files_only=False, **kwargs
    ):
        """Load a scalar reward head or initialize one from a backbone checkpoint."""
        opts = dict(revision=revision, local_files_only=local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(source, **opts)
        model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=1, **opts, **kwargs
        )
        return cls(model, tokenizer)

    def scores(self, prompts, responses):
        """Encode paired segments using this reward tokenizer's separator convention."""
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
        return pairwise_reward_loss(
            self.scores(prompts, chosen), self.scores(prompts, rejected)
        )
