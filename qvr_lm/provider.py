"""Runtime provider for the foreign handlers declared in lm.checkpoint."""

from quivers.qiec import CoreRuntimeProvider, RuntimeClause, RuntimeHandler
from quivers.qiec.numbers import host_value, machine_value

from .model import Checkpoint
from .training import TokenTrainer


class CheckpointProvider:
    name = "lm"

    def __init__(self, model, learning_rate=3e-5):
        self.model = model
        self.learning_rate = learning_rate

    def validator_for(self, type_):
        return None

    def attach(self, module, attachments):
        trainer = None

        def update(batch):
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
    """Bind a package's named foreign operations through Quivers' numeric domain."""
    operation_names = {
        op.id: op.name for effect in module.effects for op in effect.operations
    }
    core = CoreRuntimeProvider()

    def clause(function, validator):
        def invoke(request, resume, context):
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
    """Construct the provider selected by qvr run --runtime."""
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
