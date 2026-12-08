"""Tiny random model shared by the LLM tests (built here, nothing is downloaded)."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM


@pytest.fixture
def tiny_model(tmp_path):
    """Same architecture as Qwen3-1.7B, very small, with random weights."""
    words = ["<unk>", "<pad>", "<eos>", "<think>", "</think>", "user", "system", "assistant", "TOTAL", "DATE"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    fast.chat_template = ("{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}assistant "
                          "{% if not enable_thinking %}<think> </think> {% endif %}")
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(words), hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                         head_dim=8, pad_token_id=1, eos_token_id=2, bos_token_id=None))
    # Qwen3 asks for sampling by default: the script must turn it off.
    model.generation_config.update(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
    fast.save_pretrained(tmp_path)
    model.save_pretrained(tmp_path)
    return tmp_path
