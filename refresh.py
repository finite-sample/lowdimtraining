"""Keep the current gradient and the incoming momentum at each refresh."""

import torch
from torch.nn.functional import cross_entropy


def train(x, y, start, steps, rate, momentum, period):
    w, h, bias = [t.clone() for t in start]
    velocity = torch.zeros_like(w)
    vh, vb = torch.zeros_like(h), torch.zeros_like(bias)
    h.requires_grad_()
    bias.requires_grad_()
    for step in range(0, steps, period):
        # One dense backward pass. The first update in each block is exact
        # because both terms in the momentum update lie in the basis.
        w.requires_grad_()
        anchor = x @ w
        loss = cross_entropy(anchor.tanh() @ h + bias, y)
        gw, gh, gb = torch.autograd.grad(loss, (w, h, bias))
        with torch.no_grad():
            span = torch.cat([gw, velocity], 1) if step and momentum else gw
            q = torch.linalg.qr(span).Q
            z = x @ q
            anchor = anchor.detach()
            coords = x.new_zeros(q.size(1), w.size(1)).requires_grad_()
            vc = q.T @ velocity
            gc = q.T @ gw
        for offset in range(min(period, steps - step)):
            if offset:
                features = torch.addmm(anchor, z, coords).tanh()
                loss = cross_entropy(features @ h + bias, y)
                gc, gh, gb = torch.autograd.grad(loss, (coords, h, bias))
            with torch.no_grad():
                for p, v, g in ((coords, vc, gc), (h, vh, gh), (bias, vb, gb)):
                    v.mul_(momentum).add_(g)
                    p.add_(v, alpha=-rate)
        with torch.no_grad():
            w.addmm_(q, coords)
            velocity = q @ vc
    return w.detach(), h.detach(), bias.detach()
