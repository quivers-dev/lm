"""Text and token interfaces to causal, masked and conditional checkpoints."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from .batches import Batch, IGNORE, Task, align

_FACTORIES = {
    "causal": "AutoModelForCausalLM",
    "masked": "AutoModelForMaskedLM",
    "seq2seq": "AutoModelForSeq2SeqLM",
}


def _transformers():
    try:
        import transformers
    except ModuleNotFoundError as error:
        if error.name != "transformers":
            raise
        raise ImportError(
            "Install qvr-lm with the 'checkpoints' extra to load Transformers models"
        ) from error
    return transformers


@contextmanager
def evaluation_mode(module):
    # Restore per-submodule modes, including frozen submodules kept in eval mode.
    modes = [(part, part.training) for part in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for part, mode in modes:
            part.training = mode


@contextmanager
def evaluating(module):
    with evaluation_mode(module), torch.no_grad():
        yield


@dataclass
class Checkpoint:
    model: torch.nn.Module
    tokenizer: object
    task: Task = "causal"

    def __post_init__(self):
        if self.task not in _FACTORIES:
            raise ValueError("task must be causal, masked, or seq2seq")

    @classmethod
    def from_pretrained(
        cls,
        source,
        task: Task = "causal",
        *,
        revision=None,
        local_files_only=False,
        device=None,
        token=None,
        cache_dir=None,
        **model_options,
    ):
        """Load matching model and tokenizer revisions from a directory or the Hub."""
        if task not in _FACTORIES:
            raise ValueError("task must be causal, masked, or seq2seq")
        hf = _transformers()
        factory = getattr(hf, _FACTORIES[task])
        options = dict(
            revision=revision,
            local_files_only=local_files_only,
            token=token,
            cache_dir=cache_dir,
        )
        tokenizer = hf.AutoTokenizer.from_pretrained(source, **options)
        model = factory.from_pretrained(source, **options, **model_options)
        if device is not None:
            model.to(device)
        return cls(model, tokenizer, task)

    @classmethod
    def from_config(cls, config, tokenizer, task: Task = "causal"):
        """Initialize new parameters for a Transformers configuration."""
        if task not in _FACTORIES:
            raise ValueError("task must be causal, masked, or seq2seq")
        factory = getattr(_transformers(), _FACTORIES[task])
        return cls(factory.from_config(config), tokenizer, task)

    def save(self, directory):
        """Write the model and tokenizer in Transformers checkpoint format."""
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)

    def with_adapter(self, config):
        """Attach a PEFT configuration (e.g. LoRA) to this model for training."""
        from peft import get_peft_model

        return Checkpoint(get_peft_model(self.model, config), self.tokenizer, self.task)

    def load_adapter(self, source, *, trainable=False, **options):
        """Load saved PEFT weights onto the matching base model."""
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            self.model, source, is_trainable=trainable, **options
        )
        return Checkpoint(model, self.tokenizer, self.task)

    @property
    def device(self):
        return self.model.get_input_embeddings().weight.device

    @property
    def pad_id(self):
        for name in ("pad_token_id", "eos_token_id", "bos_token_id"):
            value = getattr(self.tokenizer, name, None)
            if value is not None:
                return value
        # Padding is identified exclusively by the attention and supervision masks.
        return 0

    def batch(self, texts, *, targets=None, mask_positions=None):
        """Tokenize a text batch, optionally with completion or decoder targets.

        Masked positions index the encoded input, including any special tokens.
        For causal pairs the boundary is explicit: each side is tokenized separately.
        """
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if isinstance(targets, str):
            targets = [targets]
        if targets is not None:
            targets = list(targets)
            if len(targets) != len(texts):
                raise ValueError("provide one target per input")
        if self.task == "masked" and (targets is not None or mask_positions is None):
            raise ValueError(
                "masked training needs mask_positions on the original text"
            )
        if self.task != "masked" and mask_positions is not None:
            raise ValueError("mask_positions requires a masked model")
        if self.task == "seq2seq" and targets is None:
            raise ValueError("provide target text for every source")
        if mask_positions is not None and len(mask_positions) != len(texts):
            raise ValueError("provide mask positions for every row")

        inputs, labels = [], []
        for i, text in enumerate(texts):
            paired = self.task == "causal" and targets is not None
            ids = list(self.tokenizer.encode(text, add_special_tokens=not paired))
            if self.task == "seq2seq":
                target = self.tokenizer(text_target=targets[i])["input_ids"]
            elif self.task == "masked":
                positions = list(mask_positions[i])
                if not positions or any(
                    type(p) is not int or p < 0 or p >= len(ids) for p in positions
                ):
                    raise ValueError(
                        "mask positions must identify tokens in the encoded input"
                    )
                if self.tokenizer.mask_token_id is None:
                    raise ValueError("the tokenizer needs a mask token")
                target = [IGNORE] * len(ids)
                for pos in set(positions):
                    target[pos] = ids[pos]
                    ids[pos] = self.tokenizer.mask_token_id
            elif paired:
                if not ids:
                    if self.tokenizer.bos_token_id is None:
                        raise ValueError(
                            "an empty prompt needs a beginning-of-sequence token"
                        )
                    ids = [self.tokenizer.bos_token_id]
                suffix = self.tokenizer.encode(targets[i], add_special_tokens=False)
                target = [IGNORE] * len(ids) + suffix
                ids = ids + suffix
            else:
                target = ids.copy()
            inputs.append(ids)
            labels.append(target)
        return Batch.from_rows(inputs, labels, self.pad_id)

    def chat_batch(self, conversations):
        """Supervise assistant spans marked by the tokenizer's generation template."""
        if self.task != "causal":
            raise ValueError("chat_batch requires a causal LM")
        inputs, labels = [], []
        for turns in conversations:
            encoded = self.tokenizer.apply_chat_template(
                turns,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
            )
            ids, mask = encoded["input_ids"], encoded["assistant_masks"]
            if not any(mask):
                raise ValueError(
                    "the chat template must mark assistant generation spans"
                )
            inputs.append(ids)
            labels.append(
                [
                    tok if supervised else IGNORE
                    for tok, supervised in zip(ids, mask, strict=True)
                ]
            )
        return Batch.from_rows(inputs, labels, self.pad_id)

    def predictions(self, batch):
        """Return aligned logits, labels and a Boolean supervision mask with gradients."""
        batch = batch.to(self.device)
        options = dict(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
        if self.task == "seq2seq":
            prepare = getattr(self.model, "prepare_decoder_input_ids_from_labels", None)
            if prepare is None:
                options["labels"] = batch.labels
            else:
                options["decoder_input_ids"] = prepare(labels=batch.labels)
        logits = self.model(**options).logits
        return align(logits, batch, self.task)

    def log_probs(self, batch):
        """One differentiable conditional token log probability per selected position."""
        logits, targets, mask = self.predictions(batch)
        logp = (
            logits.float()
            .log_softmax(-1)
            .gather(-1, targets.masked_fill(~mask, 0).unsqueeze(-1))
        )
        return logp.squeeze(-1).masked_fill(~mask, 0), mask

    def score(self, batch):
        """Return the sum of log probabilities and the target count for each sequence."""
        with evaluating(self.model):
            values, mask = self.log_probs(batch)
            return values.sum(-1), mask.sum(-1)

    def complete(self, prompt, limit=32, **decoding):
        """Decode a continuation or conditional output; pass generate options by name."""
        if self.task == "masked":
            raise ValueError("use fill_mask with a masked model")
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a nonnegative integer")
        if limit == 0:
            return ""
        ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        if ids.shape[1] == 0:
            if self.tokenizer.bos_token_id is None:
                raise ValueError("an empty prompt needs a beginning-of-sequence token")
            ids = ids.new_tensor([[self.tokenizer.bos_token_id]])
        with evaluating(self.model):
            tokens = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=limit,
                **decoding,
            )[0]
        if self.task == "causal":
            tokens = tokens[ids.shape[1] :]
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def mask_distribution(self, sentence):
        if self.task != "masked" or self.tokenizer.mask_token_id is None:
            raise ValueError("this operation requires a masked language model")
        inputs = self.tokenizer(sentence, return_tensors="pt").to(self.device)
        positions = (
            (inputs["input_ids"][0] == self.tokenizer.mask_token_id).nonzero().flatten()
        )
        if len(positions) != 1:
            raise ValueError("include exactly one mask token")
        with evaluating(self.model):
            return (
                self.model(**inputs).logits[0, positions.item()].float().log_softmax(-1)
            )

    def fill_mask(self, sentence):
        token = self.mask_distribution(sentence).argmax().item()
        return self.tokenizer.decode([token])

    def masked_log_probability(self, sentence, candidate):
        """Score one replacement token given both sides of a mask."""
        ids = self.tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("a masked candidate must encode to one token")
        return self.mask_distribution(sentence)[ids[0]].item()

    def log_probability(self, context, continuation):
        """Conditional log probability of the continuation under its target encoding."""
        if self.task == "masked":
            raise ValueError(
                "use masked_log_probability for one masked-token conditional"
            )
        batch = self.batch(context, targets=continuation)
        return self.score(batch)[0].item()

    def as_distribution(self, context="", *, start=None, stops=None, max_length=None):
        """Expose the differentiable distribution on terminated token continuations."""
        from .autoregressive import checkpoint_distribution

        return checkpoint_distribution(self, context, start=start, stops=stops, max_length=max_length)

    def terminated_log_probability(self, tokens, *, start=None, stops=None):
        """Score a complete causal token string, including the probability of stopping."""
        if self.task != "causal":
            raise ValueError("terminated_log_probability needs a causal model")
        if start is None:
            start = self.tokenizer.bos_token_id
        if stops is None:
            stops = self.model.generation_config.eos_token_id
            if stops is None:
                stops = self.tokenizer.eos_token_id
        if isinstance(stops, int):
            stops = [stops]
        if start is None or not stops:
            raise ValueError("specify a start token and at least one stop token")
        stops = sorted(set(stops))
        tokens = list(tokens)
        width = self.model.get_output_embeddings().weight.shape[0]
        if any(
            type(t) is not int or not 0 <= t < width for t in [start, *stops, *tokens]
        ):
            raise ValueError("token IDs must be integers within the vocabulary")
        if set(tokens).intersection(stops):
            raise ValueError("provide the string without its stop token")
        ids = torch.tensor([[start, *tokens]], device=self.device)
        with evaluating(self.model):
            logits = self.model(
                input_ids=ids, attention_mask=torch.ones_like(ids)
            ).logits[0]
            logp = logits.float().log_softmax(-1)
            emissions = logp[:-1].gather(-1, ids[0, 1:, None]).sum()
            stop = torch.logsumexp(logp[-1, stops], dim=0)
            return (emissions + stop).item()
