"""Text and token interfaces to causal, masked and conditional checkpoints."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from .batches import Batch, IGNORE, Task, align

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

_FACTORIES = {
    "causal": "AutoModelForCausalLM",
    "masked": "AutoModelForMaskedLM",
    "seq2seq": "AutoModelForSeq2SeqLM",
}


def _transformers():
    """Import the Transformers library, explaining how to install it if absent.

    Returns
    -------
    types.ModuleType
        The imported `transformers` package.

    Raises
    ------
    ImportError
        If `transformers` itself is not installed. The message names the
        `checkpoints` extra.
    ModuleNotFoundError
        If a different module is missing while `transformers` is imported.
    """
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
    """Put a module in evaluation mode for the duration of a `with` block.

    On exit, each submodule's `training` flag is restored to its earlier
    value, so frozen submodules that were already in evaluation mode stay
    there. Gradients are left enabled.

    Parameters
    ----------
    module : torch.nn.Module
        The module to switch.

    Yields
    ------
    None
        Control passes to the block once the module is in evaluation mode.
    """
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
    """Disable gradients and use evaluation mode for the duration of a block.

    Parameters
    ----------
    module : torch.nn.Module
        The module to switch. Its per-submodule modes are restored on exit.

    Yields
    ------
    None
        Control passes to the block inside `evaluation_mode` and
        `torch.no_grad`.
    """
    with evaluation_mode(module), torch.no_grad():
        yield


@dataclass
class Checkpoint:
    """A Transformers model, its tokenizer, and the task relating the two.

    All log probabilities are natural logarithms (nats).

    Attributes
    ----------
    model : torch.nn.Module
        A Transformers model with a language-modeling head.
    tokenizer : transformers.PreTrainedTokenizerBase
        The tokenizer whose IDs index the model's vocabulary.
    task : {"causal", "masked", "seq2seq"}
        Whether the model predicts the next token, a masked token, or a
        decoder sequence conditioned on a source.

    Raises
    ------
    ValueError
        If `task` is not one of the three task names.
    """

    model: torch.nn.Module
    tokenizer: "PreTrainedTokenizerBase"
    task: Task = "causal"

    def __post_init__(self):
        """Validate the task name.

        Raises
        ------
        ValueError
            If `task` is not `"causal"`, `"masked"`, or `"seq2seq"`.
        """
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
        """Load matching model and tokenizer revisions from a directory or the Hub.

        Parameters
        ----------
        source : str or os.PathLike
            Local checkpoint directory or Hub repository name.
        task : {"causal", "masked", "seq2seq"}, default "causal"
            Selects the Transformers auto-model class.
        revision : str or None, default None
            Branch, tag, or commit of a Hub repository, applied to both the model
            and the tokenizer.
        local_files_only : bool, default False
            Whether to forbid network access.
        device : torch.device, str, or None, default None
            Device to move the model to. `None` leaves it where it was loaded.
        token : str, bool, or None, default None
            Hub access token.
        cache_dir : str, os.PathLike, or None, default None
            Download cache directory.
        **model_options
            Further keyword arguments for the model's `from_pretrained` only.

        Returns
        -------
        Checkpoint
            The loaded model and tokenizer.

        Raises
        ------
        ValueError
            If `task` is not one of the three task names.
        ImportError
            If Transformers is not installed.
        """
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
        """Initialize new parameters for a Transformers configuration.

        Parameters
        ----------
        config : transformers.PretrainedConfig
            Architecture configuration.
        tokenizer : transformers.PreTrainedTokenizerBase
            Tokenizer to pair with the new model.
        task : {"causal", "masked", "seq2seq"}, default "causal"
            Selects the Transformers auto-model class.

        Returns
        -------
        Checkpoint
            A checkpoint with freshly initialized weights.

        Raises
        ------
        ValueError
            If `task` is not one of the three task names.
        ImportError
            If Transformers is not installed.
        """
        if task not in _FACTORIES:
            raise ValueError("task must be causal, masked, or seq2seq")
        factory = getattr(_transformers(), _FACTORIES[task])
        return cls(factory.from_config(config), tokenizer, task)

    def save(self, directory):
        """Write the model and tokenizer in Transformers checkpoint format.

        Parameters
        ----------
        directory : str or os.PathLike
            Destination directory.
        """
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)

    def with_adapter(self, config):
        """Attach a PEFT configuration (e.g. LoRA) to this model for training.

        Parameters
        ----------
        config : peft.PeftConfig
            Adapter configuration.

        Returns
        -------
        Checkpoint
            A checkpoint wrapping the adapted model with the same tokenizer and
            task.
        """
        from peft import get_peft_model

        return Checkpoint(get_peft_model(self.model, config), self.tokenizer, self.task)

    def load_adapter(self, source, *, trainable=False, **options):
        """Load saved PEFT weights onto the matching base model.

        Parameters
        ----------
        source : str or os.PathLike
            Adapter directory or Hub repository name.
        trainable : bool, default False
            Whether the adapter weights require gradients.
        **options
            Further keyword arguments for `peft.PeftModel.from_pretrained`.

        Returns
        -------
        Checkpoint
            A checkpoint wrapping the adapted model with the same tokenizer and
            task.
        """
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            self.model, source, is_trainable=trainable, **options
        )
        return Checkpoint(model, self.tokenizer, self.task)

    @property
    def device(self):
        """Report the device of the input embedding matrix.

        Returns
        -------
        torch.device
            The device on which batches must be placed.
        """
        return self.model.get_input_embeddings().weight.device

    @property
    def pad_id(self):
        """Choose the ID written at padded input positions.

        The first defined of the tokenizer's padding, end-of-sequence, and
        beginning-of-sequence IDs is used, and zero when none is defined. The
        choice does not affect scores, since padding is identified by the
        attention and supervision masks alone.

        Returns
        -------
        int
            The padding ID.
        """
        for name in ("pad_token_id", "eos_token_id", "bos_token_id"):
            value = getattr(self.tokenizer, name, None)
            if value is not None:
                return value
        # Padding is identified exclusively by the attention and supervision masks.
        return 0

    def batch(self, texts, *, targets=None, mask_positions=None):
        """Tokenize a text batch, optionally with completion or decoder targets.

        The labels depend on the task. A causal model without targets supervises
        every token of the text, which is encoded with special tokens. A causal
        model with targets encodes prompt and target separately without special
        tokens, concatenates them, and supervises the target tokens only, so the
        boundary is explicit. An empty prompt is replaced by the
        beginning-of-sequence token. A seq2seq model encodes the text as the source
        and the target with the tokenizer's target convention. A masked model
        replaces the listed positions of the encoded input (special tokens
        included in the indexing) by the mask token and supervises exactly those
        positions.

        Parameters
        ----------
        texts : str or Iterable[str]
            Input texts. A single string is a batch of one.
        targets : str, Iterable[str], or None, default None
            One target per text. Required for seq2seq, optional for causal, and
            forbidden for masked models.
        mask_positions : Sequence[Iterable[int]] or None, default None
            For a masked model, the nonempty positions to mask in each encoded
            row.

        Returns
        -------
        Batch
            Right-padded inputs, attention mask, and labels.

        Raises
        ------
        ValueError
            If the number of targets or position lists differs from the number of
            texts, the combination of arguments does not fit the task, a mask
            position is empty, not an `int`, or outside the encoded input, the
            tokenizer lacks a required mask or beginning-of-sequence token, or a
            text encodes to no tokens.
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
        """Build a batch that supervises the assistant spans of conversations.

        Each conversation is rendered with the tokenizer's chat template, and the
        template's assistant mask selects the supervised tokens.

        Parameters
        ----------
        conversations : Iterable[list[dict[str, str]]]
            Conversations, each a list of role and content messages accepted by
            `apply_chat_template`.

        Returns
        -------
        Batch
            Right-padded inputs with labels equal to the input IDs on assistant
            tokens and `IGNORE` elsewhere.

        Raises
        ------
        ValueError
            If the model is not causal, the template marks no assistant token in a
            conversation, or `conversations` is empty.
        """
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
        """Run the model and align its logits with the batch labels.

        The batch is moved to the model device. Gradients flow to the logits. For
        a seq2seq model the decoder inputs are derived from the labels.

        Parameters
        ----------
        batch : Batch
            Inputs and labels built for this checkpoint's task.

        Returns
        -------
        logits : torch.Tensor
            Logits of shape `[batch, positions, vocabulary]`, with the last time
            step removed for a causal model.
        labels : torch.Tensor
            Target IDs of shape `[batch, positions]`, shifted by one for a causal
            model.
        mask : torch.Tensor
            Boolean supervision mask of shape `[batch, positions]`.

        Raises
        ------
        ValueError
            If the logits and labels cannot be aligned for the task.
        """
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
        """Compute one conditional token log probability per selected position.

        The logits are converted to `float32`, normalized with a log-softmax over
        the vocabulary, and read at the target IDs. The values are differentiable.

        Parameters
        ----------
        batch : Batch
            Inputs and labels built for this checkpoint's task.

        Returns
        -------
        values : torch.Tensor
            Log probabilities in nats of shape `[batch, positions]`, zero at
            unselected positions.
        mask : torch.Tensor
            Boolean supervision mask of the same shape.

        Raises
        ------
        ValueError
            If the logits and labels cannot be aligned for the task.
        """
        logits, targets, mask = self.predictions(batch)
        logp = (
            logits.float()
            .log_softmax(-1)
            .gather(-1, targets.masked_fill(~mask, 0).unsqueeze(-1))
        )
        return logp.squeeze(-1).masked_fill(~mask, 0), mask

    def score(self, batch):
        """Sum the target log probabilities of each sequence without gradients.

        Parameters
        ----------
        batch : Batch
            Inputs and labels built for this checkpoint's task.

        Returns
        -------
        totals : torch.Tensor
            Summed log probability in nats of each row's targets, shape `[batch]`.
        counts : torch.Tensor
            Number of targets in each row, shape `[batch]`.

        Raises
        ------
        ValueError
            If the logits and labels cannot be aligned for the task.
        """
        with evaluating(self.model):
            values, mask = self.log_probs(batch)
            return values.sum(-1), mask.sum(-1)

    def complete(self, prompt, limit=32, **decoding):
        """Decode a continuation of a prompt or a conditional output.

        The model's `generate` method runs in evaluation mode without gradients.
        An empty encoded prompt is replaced by the beginning-of-sequence token. For
        a causal model the prompt tokens are removed from the result.

        Parameters
        ----------
        prompt : str
            Causal prompt or seq2seq source text.
        limit : int, default 32
            Largest number of generated tokens. Zero returns the empty string
            without running the model.
        **decoding
            Keyword arguments for `generate`, such as `do_sample` or `num_beams`.

        Returns
        -------
        str
            The decoded text with special tokens removed.

        Raises
        ------
        ValueError
            If the model is masked, `limit` is not a nonnegative `int`, or the
            prompt is empty and the tokenizer has no beginning-of-sequence token.
        """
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
        """Compute the distribution over the vocabulary at a single mask token.

        Parameters
        ----------
        sentence : str
            Text containing exactly one occurrence of the tokenizer's mask token.

        Returns
        -------
        torch.Tensor
            Log probabilities in nats of shape `[vocabulary]`, computed in
            `float32` without gradients.

        Raises
        ------
        ValueError
            If the model is not masked, the tokenizer has no mask token, or the
            encoded sentence does not contain exactly one mask token.
        """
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
        """Decode the most probable token at a single mask.

        Parameters
        ----------
        sentence : str
            Text containing exactly one occurrence of the tokenizer's mask token.

        Returns
        -------
        str
            The decoded text of the highest-probability token.

        Raises
        ------
        ValueError
            If the model is not masked, the tokenizer has no mask token, or the
            encoded sentence does not contain exactly one mask token.
        """
        token = self.mask_distribution(sentence).argmax().item()
        return self.tokenizer.decode([token])

    def masked_log_probability(self, sentence, candidate):
        """Score one replacement token given both sides of a mask.

        Parameters
        ----------
        sentence : str
            Text containing exactly one occurrence of the tokenizer's mask token.
        candidate : str
            Replacement text that encodes, without special tokens, to exactly one
            token.

        Returns
        -------
        float
            Log probability in nats of the candidate token at the mask.

        Raises
        ------
        ValueError
            If `candidate` does not encode to one token, the model is not masked,
            the tokenizer has no mask token, or the encoded sentence does not
            contain exactly one mask token.
        """
        ids = self.tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("a masked candidate must encode to one token")
        return self.mask_distribution(sentence)[ids[0]].item()

    def log_probability(self, context, continuation):
        """Compute the conditional log probability of a continuation.

        The value is `sum_t log p(c_t | context, c_<t)` over the tokens of the
        continuation under its target encoding. For a causal model no stopping
        probability is included.

        Parameters
        ----------
        context : str
            Causal prompt or seq2seq source text.
        continuation : str
            Text whose tokens are scored.

        Returns
        -------
        float
            Log probability in nats.

        Raises
        ------
        ValueError
            If the model is masked, or if the batch cannot be built (for instance,
            an empty causal prompt without a beginning-of-sequence token).
        """
        if self.task == "masked":
            raise ValueError(
                "use masked_log_probability for one masked-token conditional"
            )
        batch = self.batch(context, targets=continuation)
        return self.score(batch)[0].item()

    def as_distribution(self, context="", *, start=None, stops=None, max_length=None):
        """Expose the differentiable distribution on terminated continuations.

        Parameters
        ----------
        context : str, default ""
            Causal prompt or seq2seq source text.
        start : int or None, default None
            Start token ID. `None` selects the checkpoint's default.
        stops : int, Iterable[int], or None, default None
            Stop IDs. `None` selects the end-of-sequence ID of the generation
            configuration, then that of the tokenizer.
        max_length : int or None, default None
            Largest number of completion tokens. `None` selects the remaining
            context window when one is known.

        Returns
        -------
        AutoregressiveLM
            Distribution over completion token tuples.

        Raises
        ------
        ValueError
            If the model is masked, no stop ID can be determined, or the input or
            `max_length` does not fit the context window.
        """
        from .autoregressive import checkpoint_distribution

        return checkpoint_distribution(
            self, context, start=start, stops=stops, max_length=max_length
        )

    def terminated_log_probability(self, tokens, *, start=None, stops=None):
        """Score a complete causal token string, including its termination.

        For tokens `w_1 ... w_n` after the start token the value is

            sum_t log p(w_t | start, w_<t) + log sum_{s in stops} p(s | start, w)

        computed in `float32` from one forward pass without gradients.

        Parameters
        ----------
        tokens : Iterable[int]
            Token IDs of the string, without start or stop tokens.
        start : int or None, default None
            Start token ID. `None` selects the tokenizer's beginning-of-sequence
            ID.
        stops : int, Iterable[int], or None, default None
            Stop IDs. `None` selects the end-of-sequence ID of the generation
            configuration, then that of the tokenizer.

        Returns
        -------
        float
            Log probability in nats.

        Raises
        ------
        ValueError
            If the model is not causal, no start or stop token is available, an ID
            is not an `int` inside the output vocabulary, or `tokens` contains a
            stop ID.
        """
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
