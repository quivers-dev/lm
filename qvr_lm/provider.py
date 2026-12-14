"""Runtime provider for the foreign handlers declared in lm.checkpoint."""

from quivers.qiec import CoreRuntimeProvider, RuntimeClause, RuntimeHandler
from quivers.qiec.numbers import host_value, machine_value

from .model import Checkpoint
from .training import TokenTrainer


class CheckpointProvider:
    """Quivers runtime provider backed by one checkpoint.

    Parameters
    ----------
    model : Checkpoint
        The checkpoint that serves scoring, generation, and updates.
    learning_rate : float, default 3e-5
        Learning rate of the trainer created on the first update.

    Attributes
    ----------
    name : str
        Provider name, `"lm"`.
    model : Checkpoint
        The wrapped checkpoint.
    learning_rate : float
        Learning rate for the lazily created trainer.
    """

    name = "lm"

    def __init__(self, model, learning_rate=3e-5):
        """Store the checkpoint and the learning rate.

        Parameters
        ----------
        model : Checkpoint
            The checkpoint that serves scoring, generation, and updates.
        learning_rate : float, default 3e-5
            Learning rate of the trainer created on the first update.
        """
        self.model = model
        self.learning_rate = learning_rate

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

    def attach(self, module, attachments):
        """Bind the checkpoint handlers of a module to this model.

        The stateful handler `lm_adapt_checkpoint` (owned by `lm.adaptation`) gets
        `supervise` (one update on a prompt and target), `restore_token` (one
        update on a single masked position), and `assess` (masked or conditional
        log probability, by task). The handler `lm_score_checkpoint` gets
        `evaluate`, `evaluate_mask`, and `terminate` (log probability of the
        encoded text as a complete string). The handler `lm_text_checkpoint` gets
        `generate_text` (greedy decoding) and `fill_gap`. The last two are owned by
        `lm.checkpoint`. All updates share one trainer.

        Parameters
        ----------
        module : quivers core module
            The loaded program whose handlers are bound.
        attachments : quivers runtime attachments
            Registry that receives the bound handlers.
        """
        trainer = None

        def update(batch):
            """Take one token-likelihood step, creating the trainer on first use.

            Parameters
            ----------
            batch : Batch
                Supervised batch built for the checkpoint's task.

            Returns
            -------
            float
                Loss before the update, in nats per supervised token.

            Raises
            ------
            ValueError
                If the model has no trainable parameters or the batch has no
                supervised token.
            """
            nonlocal trainer
            if trainer is None:
                trainer = TokenTrainer(self.model, learning_rate=self.learning_rate)
            return trainer.step(batch)

        calls = {
            "lm_adapt_checkpoint": {
                "supervise": lambda prompt, target: update(
                    self.model.batch(prompt, targets=target)
                ),
                "restore_token": lambda text, index: update(
                    self.model.batch(text, mask_positions=[[index]])
                ),
                "assess": (
                    self.model.masked_log_probability
                    if self.model.task == "masked"
                    else self.model.log_probability
                ),
            },
            "lm_score_checkpoint": {
                "evaluate": self.model.log_probability,
                "evaluate_mask": self.model.masked_log_probability,
                "terminate": lambda text: self.model.terminated_log_probability(
                    self.model.tokenizer.encode(text, add_special_tokens=False)
                ),
            },
            "lm_text_checkpoint": {
                "generate_text": lambda text, limit: self.model.complete(
                    text, limit, do_sample=False, num_beams=1
                ),
                "fill_gap": self.model.fill_mask,
            },
        }
        owners = {key: "lm.checkpoint" for key in calls}
        owners["lm_adapt_checkpoint"] = "lm.adaptation"
        bind_calls(module, attachments, calls, owners, {"lm_adapt_checkpoint"})


def bind_calls(module, attachments, calls, owners, stateful):
    """Bind a package's named foreign operations to a module's handlers.

    For each handler of the module whose name (after an optional `owner:`
    prefix) appears in `calls` and whose owner, when given, matches `owners`,
    every clause is bound to the Python function registered for its
    operation. Arguments are converted from Quivers' numeric domain to host
    values, and the result is converted back to the operation's result type
    before the computation resumes.

    Parameters
    ----------
    module : quivers core module
        The loaded program, providing `effects` and `handlers`.
    attachments : quivers runtime attachments
        Registry that receives one `RuntimeHandler` per bound handler.
    calls : dict[str, dict[str, Callable]]
        Maps a handler name to its functions, keyed by operation name.
    owners : dict[str, str]
        Maps a handler name to the package module that declares it.
    stateful : set[str]
        Handler names whose context must not be duplicated because their
        operations mutate state.

    Raises
    ------
    KeyError
        If a bound handler has a clause whose operation has no registered
        function.
    """
    operation_names = {
        op.id: op.name for effect in module.effects for op in effect.operations
    }
    core = CoreRuntimeProvider()

    def clause(function, validator):
        """Wrap a Python function as a runtime clause.

        Parameters
        ----------
        function : Callable
            The host implementation of one operation.
        validator : Callable or None
            Validator for the handler's output type.

        Returns
        -------
        RuntimeClause
            Clause that calls `function` and resumes with its converted result.
        """

        def invoke(request, resume, context):
            """Call the host function on converted arguments and resume.

            Parameters
            ----------
            request : quivers runtime request
                The operation request, carrying `arguments` and the core operation.
            resume : Callable
                Continuation that receives the machine value of the result.
            context : quivers runtime context
                Execution context, providing the numeric domain of the attachments.

            Returns
            -------
            quivers runtime value
                Whatever `resume` returns.
            """
            result = function(*(host_value(arg) for arg in request.arguments))
            value = machine_value(
                request.core.result_type, result, context.attachments.numbers
            )
            return resume(value)

        return RuntimeClause(invoke=invoke, result_validator=validator)

    for handler in module.handlers:
        owner, _, name = handler.name.rpartition(":")
        if owner and owner != owners.get(name):
            continue
        if name not in calls:
            continue
        input_validator = core.validator_for(handler.input_type)
        output_validator = core.validator_for(handler.output_type)
        clauses = {
            c.operation: clause(
                calls[name][operation_names[c.operation]], output_validator
            )
            for c in handler.clauses
        }
        attachments.bind_handler(
            RuntimeHandler(
                definition=handler,
                clauses=clauses,
                input_validator=input_validator,
                output_validator=output_validator,
                duplicable_context=(name not in stateful),
            )
        )


def from_options(options):
    """Construct the provider selected by `qvr run --runtime`.

    Parameters
    ----------
    options : dict
        Mapping with a required `source` and the optional keys `task`,
        `revision`, `local_files_only`, `device`, `learning_rate` (default
        `3e-5`), and `adapter` (a PEFT adapter to load as trainable). All but
        the last two are passed to `Checkpoint.from_pretrained`.

    Returns
    -------
    CheckpointProvider
        Provider wrapping the loaded checkpoint.

    Raises
    ------
    ValueError
        If `source` is not a nonempty string, an unknown key is present, or
        `task` is invalid.
    ImportError
        If Transformers is not installed.
    """
    allowed = {
        "source",
        "task",
        "revision",
        "local_files_only",
        "device",
        "learning_rate",
        "adapter",
    }
    if not isinstance(options.get("source"), str) or not options["source"]:
        raise ValueError("lm runtime needs a checkpoint source")
    if unknown := set(options) - allowed:
        raise ValueError(f"unknown lm runtime options: {sorted(unknown)}")
    options = dict(options)
    rate = options.pop("learning_rate", 3e-5)
    adapter = options.pop("adapter", None)
    model = Checkpoint.from_pretrained(**options)
    if adapter is not None:
        model = model.load_adapter(
            adapter,
            trainable=True,
            local_files_only=options.get("local_files_only", False),
        )
    return CheckpointProvider(model, learning_rate=rate)
