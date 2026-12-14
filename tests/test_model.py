import torch
import pytest

from tinyllm.model import ModelConfig, Transformer


torch.set_num_threads(2)


def tiny():
    torch.manual_seed(7)
    return Transformer(ModelConfig(vocab_size=64, dim=32, n_layers=2, n_heads=4, n_kv_heads=2,
                                   hidden_dim=80, max_seq_len=32))


def test_parameter_budget_and_tied_weights():
    with torch.device("meta"):
        model = Transformer(ModelConfig())
    assert model.num_parameters() == 98_985_600
    assert model.embed.weight is model.lm_head.weight


def test_causal_attention():
    model = tiny().eval()
    x = torch.randint(0, 64, (1, 9))
    z = x.clone()
    z[:, 5:] = (z[:, 5:] + 1) % 64
    with torch.no_grad():
        a = model(x)[0]
        b = model(z)[0]
    torch.testing.assert_close(a[:, :5], b[:, :5])


@pytest.mark.parametrize("chunk_size", [1, 3])
@pytest.mark.parametrize("preallocated", [False, True])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_kv_cache_matches_full_forward(chunk_size, preallocated, device):
    model = tiny().to(device).eval()
    x = torch.randint(0, 64, (2, 12), device=device)
    with torch.inference_mode():
        storage = model.make_cache(2, 12) if preallocated else None
        full = model(x)[0]
        prefix, _, cache = model(x[:, :6], cache=storage, use_cache=True)
        parts = [prefix]
        for start in range(6, 12, chunk_size):
            logits, _, cache = model(x[:, start:start+chunk_size], cache=cache, use_cache=True)
            parts.append(logits)
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-6, rtol=1e-5)
    if preallocated:
        assert cache is storage
        assert cache.length == 12
        cache = cache.layers
    assert cache[0][0].shape == (2, 2, 12, 8)


def test_sparse_loss_matches_masked_dense_gradients():
    dense, sparse = tiny(), tiny()
    tokens = torch.randint(0, 64, (2, 16))
    targets = torch.full_like(tokens, -100)
    targets[0, [3, 4]] = torch.tensor([12, 1])
    targets[1, [5, 7]] = torch.tensor([25, 19])
    _, dense_loss, _ = dense(tokens, targets, loss_only=True)
    cropped = tokens[:, :8]
    positions = torch.tensor([3, 4, 8 + 5, 8 + 7])
    labels = targets.flatten()[targets.flatten() != -100]
    logits, sparse_loss, _ = sparse(cropped, labels, loss_only=True, target_positions=positions)
    assert logits is None
    torch.testing.assert_close(dense_loss, sparse_loss)
    dense_loss.backward()
    sparse_loss.backward()
    for full, selected in zip(dense.parameters(), sparse.parameters()):
        torch.testing.assert_close(full.grad, selected.grad, atol=1e-6, rtol=1e-5)


def test_checkpointing_gradients_match():
    a, b = tiny(), tiny()
    b.gradient_checkpointing = True
    x, y = torch.randint(0, 64, (2, 8)), torch.randint(0, 64, (2, 8))
    a(x, y)[1].backward()
    b(x, y)[1].backward()
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa.grad, pb.grad)


def test_model_learns_repeated_pattern():
    model = tiny()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    tokens = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4, 1]])
    initial = model(tokens[:, :-1], tokens[:, 1:])[1].item()
    for _ in range(40):
        optimizer.zero_grad()
        loss = model(tokens[:, :-1], tokens[:, 1:])[1]
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.15 * initial


def test_context_and_head_validation():
    with pytest.raises(ValueError):
        ModelConfig(dim=33)
    with pytest.raises(ValueError):
        tiny()(torch.ones((1, 33), dtype=torch.long))
