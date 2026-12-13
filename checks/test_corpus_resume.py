import json
import random

import pytest
import torch

from qvr_lm.batches import IGNORE
from qvr_lm.corpus import (
    CausalExample,
    Document,
    Split,
    encode_documents,
    pack_causal,
    read_jsonl,
    train_byte_bpe,
)
from qvr_lm.resume import (
    BatchCursor,
    load_training_state,
    save_training_state,
    train_batches,
)


def test_streams_jsonl_and_splits_groups_in_any_shard_order(tmp_path):
    shards = [tmp_path / f"{i}.jsonl" for i in range(2)]
    for side, shard in enumerate(shards):
        with shard.open("w", encoding="utf-8") as stream:
            for i in range(30):
                stream.write(
                    json.dumps({"id": f"{i}:{side}", "text": "café", "group": str(i)})
                    + "\n"
                )
    split = Split(validation=0.25, test=0.25, seed=81)
    first = {doc.id: split.assign(doc) for doc in read_jsonl(shards)}
    assert first == {doc.id: split.assign(doc) for doc in read_jsonl(reversed(shards))}
    splits = {
        key: {doc.id for doc in split.select(read_jsonl(shards), key)}
        for key in ("train", "validation", "test")
    }
    assert all(splits.values())
    assert sum(map(len, splits.values())) == len(first) == 60
    assert all(first[f"{i}:0"] == first[f"{i}:1"] for i in range(30))
    shards[1].write_text('{"id": 2, "text": "invalid"}\n')
    with pytest.raises(ValueError, match=r"1\.jsonl:1"):
        list(read_jsonl(shards))


def test_byte_bpe_roundtrip_unicode_and_explicit_document_boundary(tmp_path):
    from transformers import AutoTokenizer

    texts = ("apples are green", "apples are green", "wood is brown")
    tokenizer = train_byte_bpe(iter(texts), vocab_size=274)
    tokenizer.save_pretrained(tmp_path)
    opened = AutoTokenizer.from_pretrained(tmp_path)
    raw = "  maçã 🌿"
    assert opened.decode(opened.encode(raw, add_special_tokens=False)) == raw
    nonempty, empty = list(
        encode_documents((Document("1", raw), Document("2", "")), opened)
    )
    assert nonempty.tokens == (
        opened.bos_token_id,
        *opened.encode(raw, add_special_tokens=False),
        opened.eos_token_id,
    )
    assert empty.tokens == (opened.bos_token_id, opened.eos_token_id)


def test_packing_preserves_context_and_each_supervision_mask():
    left = CausalExample(tuple(range(10)), tuple(i != 5 for i in range(10)))
    right = CausalExample((20, 21))
    batches = list(
        pack_causal([left, right], max_length=5, token_budget=10, pad_id=99, overlap=2)
    )
    assert all(batch.input_ids.numel() <= 10 for batch in batches)
    rows = [
        row[mask.bool()].tolist()
        for batch in batches
        for row, mask in zip(batch.input_ids, batch.attention_mask, strict=True)
    ]
    assert rows == [[0, 1, 2, 3, 4], [3, 4, 5, 6, 7], [6, 7, 8, 9], [20, 21]]
    scored = [
        value
        for batch in batches
        for value in batch.labels.flatten().tolist()
        if value != IGNORE
    ]
    assert scored == [1, 2, 3, 4, 6, 7, 8, 9, 21]
    assert all(
        (batch.labels[batch.attention_mask == 0] == IGNORE).all() for batch in batches
    )


def test_packing_is_lazy_and_skips_windows_without_supervision():
    def examples():
        yield CausalExample((0, 1), (False, False))
        for x in range(30):
            yield CausalExample((0, x + 1))
        raise AssertionError("corpus was read beyond the first batch")

    batch = next(pack_causal(examples(), max_length=2, token_budget=4, pad_id=7))
    assert batch.labels.tolist() == [[IGNORE, 1], [IGNORE, 2]]


def test_resume_matches_uninterrupted_dropout_training(tmp_path):
    numpy = pytest.importorskip("numpy")
    seed = 81
    examples = [CausalExample((0, x, x + 1, 0)) for x in range(1, 7)]

    def stream():
        return pack_causal(examples, max_length=4, token_budget=4, pad_id=0)

    def setup():
        random.seed(seed)
        numpy.random.seed(seed)
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed + 1)
        model = torch.nn.Sequential(
            torch.nn.Embedding(8, 4), torch.nn.Dropout(0.25), torch.nn.Linear(4, 8)
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.6)

        def step(batch):
            optimizer.zero_grad()
            logits = model(batch.input_ids)[:, :-1]
            loss = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), batch.labels[:, 1:].flatten()
            )
            factor = (
                1
                + random.random()
                + float(numpy.random.random())
                + torch.rand((), generator=generator)
            )
            (loss * factor).backward()
            optimizer.step()
            return loss.item()

        return model, optimizer, scheduler, {"weight": generator}, step

    control, _, control_scheduler, _, control_step = setup()
    expected = list(
        train_batches(
            control_step, stream(), BatchCursor("a"), scheduler=control_scheduler
        )
    )
    model, optimizer, scheduler, generators, step = setup()
    cursor = BatchCursor("a")
    first = list(
        train_batches(step, stream(), cursor, max_steps=2, scheduler=scheduler)
    )
    path = tmp_path / "training.pt"
    save_training_state(
        path, model, optimizer, cursor, scheduler=scheduler, generators=generators
    )

    resumed, optimizer, scheduler, generators, step = setup()
    with pytest.raises(ValueError, match="different batch stream"):
        load_training_state(path, resumed, optimizer, identity="b")
    cursor = load_training_state(
        path,
        resumed,
        optimizer,
        identity="a",
        scheduler=scheduler,
        generators=generators,
    )
    assert cursor.completed == 2
    assert (
        first + list(train_batches(step, stream(), cursor, scheduler=scheduler))
        == expected
    )
    assert cursor.completed == 6
    assert scheduler.state_dict() == control_scheduler.state_dict()
    for name, value in control.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[name])


def test_failed_update_does_not_advance_cursor():
    def step(_):
        raise RuntimeError("update failed")

    cursor = BatchCursor("stream", 1)
    with pytest.raises(RuntimeError, match="update failed"):
        list(train_batches(step, [0, 1], cursor))
    assert cursor.completed == 1
    with pytest.raises(ValueError, match="ends before"):
        list(train_batches(step, [], cursor))


def test_failed_checkpoint_replacement_preserves_previous_file(tmp_path, monkeypatch):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters())
    path = tmp_path / "state.pt"
    cursor = BatchCursor("test")
    save_training_state(path, model, optimizer, cursor)
    before = path.read_bytes()

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        save_training_state(path, model, optimizer, cursor)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_literate_workflow_runs_and_resumes(tmp_path, monkeypatch):
    from importlib.resources import files

    example = (
        files("lm").joinpath("examples", "corpus.qvr.md").read_text(encoding="utf-8")
    )
    code = example.split("```python\n", 1)[1].split("```", 1)[0]
    program = compile(code, "corpus.qvr.md", "exec")
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "corpus"
    directory.mkdir()
    docs = ({"id": str(i), "text": "the child slept " * 3} for i in range(40))
    (directory / "shard.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in docs)
    )
    exec(program, {})
    first = torch.load("training.pt", weights_only=True)["cursor"]
    report = json.loads((tmp_path / "validation.json").read_text())
    assert report["spec"]["split"] == "validation" and report["observations"] > 0
    exec(program, {})
    resumed = torch.load("training.pt", weights_only=True)["cursor"]
    assert first["identity"] == resumed["identity"]
    assert first["completed"] == 2 and resumed["completed"] == 4
