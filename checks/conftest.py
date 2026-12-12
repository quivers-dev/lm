import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import BertConfig, GPT2Config, PreTrainedTokenizerFast, T5Config

from qvr_lm import Checkpoint


@pytest.fixture
def tokenizer():
    words = [
        "[PAD]",
        "[UNK]",
        "[BOS]",
        "[EOS]",
        "[MASK]",
        "the",
        "child",
        "slept",
        "fell",
        "asleep",
    ]
    backend = Tokenizer(
        WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        mask_token="[MASK]",
    )


@pytest.fixture
def make_lm(tokenizer):
    def make(task):
        common = dict(
            vocab_size=len(tokenizer), pad_token_id=0, bos_token_id=2, eos_token_id=3
        )
        configs = {
            "causal": GPT2Config(
                **common,
                n_embd=12,
                n_layer=1,
                n_head=2,
                n_positions=40,
                attn_pdrop=0,
                embd_pdrop=0,
                resid_pdrop=0,
            ),
            "masked": BertConfig(
                **common,
                hidden_size=12,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                hidden_dropout_prob=0,
                attention_probs_dropout_prob=0,
            ),
            "seq2seq": T5Config(
                **common,
                d_model=12,
                d_kv=6,
                d_ff=16,
                num_layers=1,
                num_heads=2,
                decoder_start_token_id=0,
                dropout_rate=0,
            ),
        }
        with torch.random.fork_rng():
            torch.manual_seed(8)
            return Checkpoint.from_config(configs[task], tokenizer, task)

    return make
