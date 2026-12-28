import pytest
import torch
from torch.nn.functional import cross_entropy

from pilot import METHODS, activate, cache, fit, fold, init


@pytest.mark.parametrize("method", sorted(set(METHODS) - {"half", "full"}))
def test_cache_matches_dense_network_and_gradient(method):
    rng = torch.Generator().manual_seed(3)

    def draw(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.double)

    x, w, h, y = draw(65, 40), draw(40, 32), draw(32, 3), torch.arange(65) % 3
    history = [draw(*w.shape) for _ in range(10)]
    anchor, z, basis, coef = cache(
        x, w, draw(*w.shape), history, method, 5, y, 3
    )
    if coef is None:
        torch.testing.assert_close(activate(anchor, z, coef), x @ w)
        return
    coef = draw(*coef.shape).requires_grad_()
    fast = activate(anchor, z, coef)
    dense = x @ fold(w, basis, coef)
    torch.testing.assert_close(fast, dense)

    def loss(u):
        return cross_entropy(u.tanh() @ h, y)

    direct = torch.autograd.grad(loss(fast), coef)[0]
    reference = torch.autograd.grad(loss(dense), coef)[0]
    torch.testing.assert_close(direct, reference)


@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_full_width_reproduces_training_and_freeze_stops_updates(momentum):
    x = torch.randn(80, 10, generator=torch.Generator().manual_seed(12))
    y = torch.arange(80) % 3
    start = init(10, 3, 1)
    baseline = fit(x, y, start, "full", 1, momentum=momentum)
    cached = fit(x, y, start, "warm_span", 1, momentum=momentum)
    frozen = fit(x, y, start, "freeze", 1)
    warm = fit(x, y, start, "full", 1, steps=10)
    for a, b in zip(baseline[:3], cached[:3], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert torch.equal(frozen[0], warm[0])
    assert not torch.equal(frozen[0], cached[0])


@pytest.mark.parametrize("d,period", [(10, 10), (100, 1)])
def test_refresh_matches_full_updates_when_exact(d, period):
    from refresh import train

    x = torch.randn(80, d, generator=torch.Generator().manual_seed(11))
    y = torch.arange(80) % 3
    start = init(d, 3, 1)
    expected = fit(x, y, start, "full", 1, steps=23, momentum=0.9)
    got = train(x, y, start, 23, 0.1, 0.9, period)
    for a, b in zip(expected[:3], got, strict=True):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)


def test_refresh_matches_dense_projected_updates():
    # Independent reference computes all the gradients the cache should skip.
    from refresh import train

    x = torch.randn(60, 96, generator=torch.Generator().manual_seed(6))
    y = torch.arange(60) % 4
    start = tuple(t.double() for t in init(96, 4, 2))
    x = x.double()
    params = [p.clone().requires_grad_() for p in start]
    w, h, b = params
    v = [torch.zeros_like(p) for p in params]
    errors = []
    for step in range(23):
        loss = cross_entropy((x @ w).tanh() @ h + b, y)
        grads = list(torch.autograd.grad(loss, params))
        with torch.no_grad():
            if step % 10 == 0:
                span = torch.cat([grads[0], v[0]], 1) if step else grads[0]
                q = torch.linalg.qr(span).Q
            projected = q @ (q.T @ grads[0])
            errors.append((grads[0] - projected).norm().item())
            grads[0] = projected
            for p, vel, g in zip(params, v, grads, strict=True):
                vel.mul_(0.9).add_(g)
                p.add_(vel, alpha=-0.1)
    assert max(errors[::10]) < 1e-10
    assert max(errors) > 1e-3
    got = train(x, y, start, 23, 0.1, 0.9, 10)
    for reference, actual in zip(params, got, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-11)
