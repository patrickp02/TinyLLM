import argparse
import json

import numpy as np
import pytest
import torch

from tinyllm.data import TokenDataset
from tinyllm.inference import chat_prompt, generate, quantize_cpu
from tinyllm.model import ModelConfig, Transformer
from tinyllm.prepare import prepare, validation_member
from tinyllm.tokenizer import SPECIAL, train_tokenizer


@pytest.fixture
def tokenizer(tmp_path):
    return train_tokenizer(iter(["Hello world! How are you? I am fine. " * 20]), tmp_path / "tokenizer.json", 300)


def test_utf8_roundtrip(tokenizer):
    text = "Hello café 世界 🦊\n" + " ".join(SPECIAL)
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert set(tokenizer.encode(text)).isdisjoint(tokenizer.id(token) for token in SPECIAL)


def test_assistant_only_mask(tokenizer):
    messages = [{"role": "system", "content": "Hello"}, {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "I am fine."}]
    ids, mask = tokenizer.conversation(messages)
    supervised = [i for i, m in zip(ids, mask) if m]
    assert supervised == tokenizer.encode("I am fine.") + [tokenizer.end_id, tokenizer.eos_id]
    assert len(ids) == len(mask)


@pytest.mark.parametrize("kind", ["pretrain", "sft"])
def test_shards_and_split(tmp_path, tokenizer, kind):
    path = tmp_path / "source.jsonl"
    rows = [{"text": f"Document {i}. Hello world! " * 10} if kind == "pretrain" else
            {"messages": [{"role": "user", "content": f"Hello {i}"}, {"role": "assistant", "content": "I am fine."}]} for i in range(100)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = tmp_path / "prepared"
    prepare(argparse.Namespace(tokenizer=tokenizer.path, output=out, val_fraction=0.3, mix=None, file=str(path),
                               kind=kind, seq_len=64, shard_tokens=300, min_chars=0, max_chars=10000,
                               seed=42, max_tokens=0, max_records=0))
    data = TokenDataset(out, "train", 64, tokenizer.fingerprint)
    val = TokenDataset(out, "val", 64, tokenizer.fingerprint)
    x, y = data.batch(4, np.random.default_rng(42), "cpu")
    assert x.shape == y.shape == (4, 64)
    assert val.size > 0
    if kind == "sft":
        for target in y:
            assert target[target != -100].tolist() == tokenizer.encode("I am fine.") + [tokenizer.end_id, tokenizer.eos_id]
        compact = data.training_batch(4, np.random.default_rng(42))
        assert compact.tokens.shape[1] < x.shape[1]
        torch.testing.assert_close(compact.tokens, x[:, :compact.tokens.shape[1]])
        torch.testing.assert_close(compact.targets, y[y != -100])
        assert compact.n_targets == (y != -100).sum().item()
    with pytest.raises(ValueError, match="different tokenizer"):
        TokenDataset(out, "train", 64, "wrong")
    with pytest.raises(ValueError, match="empty"):
        prepare(argparse.Namespace(tokenizer=tokenizer.path, output=out))


def test_content_split_is_stable():
    assert validation_member("same document", 0.1) == validation_member("same document", 0.1)
    assert not validation_member("anything", 0)
    assert validation_member("anything", 1)


def test_history_trims_whole_turns(tokenizer):
    messages = [{"role": "system", "content": "Hello"}, {"role": "user", "content": "world " * 40},
                {"role": "assistant", "content": "Hello world " * 40}, {"role": "user", "content": "Hello"}]
    trimmed, ids = chat_prompt(tokenizer, messages, 20)
    assert trimmed == [messages[0], messages[-1]]
    assert len(ids) <= 20


def test_int8_and_generation(tokenizer):
    model = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size, dim=32, n_layers=2, n_heads=4,
                                   n_kv_heads=2, hidden_dim=80, max_seq_len=32)).eval()
    prompt = [tokenizer.bos_id, tokenizer.id("<|assistant|>")]
    baseline = generate(model, prompt, set(), 5, temperature=0)
    quantized = quantize_cpu(model)
    result = generate(quantized, prompt, set(), 5, temperature=0)
    assert len(baseline) == len(result) == 5
    assert "quantized" in type(quantized.layers[0].attn.q_proj).__module__
    assert model.embed.weight is model.lm_head.weight
    with torch.inference_mode():
        logits = model(torch.tensor([prompt]))[0]
        quant_logits = quantized(torch.tensor([prompt]))[0]
    torch.testing.assert_close(logits, quant_logits, rtol=0, atol=0.05)
