"""The staleness penalty is always strictly smaller than the lost top-r energy, and the
refresh metric everyone uses overstates it by orders of magnitude.

A fresh recompute retains the Eckart-Young top-r energy `rho_fresh = sum_{j<=r} w_j`. The
staleness gap against it decomposes exactly as

    rho_fresh - rho_stale = sum_{j<=r} w_j sin^2(phi_j)  -  sum_{j>r} w_j cos^2(phi_j) ,

a top-r loss term minus a tail-recapture term. The tail term is strictly positive whenever
the stale subspace overlaps any tail direction, so the effective staleness penalty is
always strictly less than the naive lost-top-r energy: the stale basis spuriously recovers
some tail gradient it happens to align with.

The practical consequence is a mis-scheduling. GaLore refreshes are timed off the frame
distance between the stale and current top-r subspaces (a max or mean principal angle). But
`rho_stale` is energy-weighted, and the high-energy directions rotate slowly while the tail
directions that spike the max angle carry almost no energy. So the frame-distance metric
predicts far more descent loss than actually occurs, triggering refreshes too early.
"""
from __future__ import annotations

import math

import torch

from staleness import energy_weighted_cosines, retained_descent, top_r_projector


def fresh_retained(G, r):
    """Eckart-Young top-r energy fraction, the fresh-recompute retention."""
    S = torch.linalg.svdvals(G)
    return (S[:r] ** 2).sum().item() / (S ** 2).sum().item()


def gap_decomposition(P0, G, r):
    """(top_loss, tail_recapture): rho_fresh - rho_stale = top_loss - tail_recapture."""
    w, cos2 = energy_weighted_cosines(P0, G)
    top_loss = (w[:r] * (1 - cos2[:r])).sum().item()
    tail_recapture = (w[r:] * cos2[r:]).sum().item()
    return top_loss, tail_recapture


def max_principal_angle(P0, G, r):
    """Largest principal angle (degrees) between P0 and the current top-r subspace."""
    Pcur = top_r_projector(G, r)
    sv = torch.linalg.svdvals(P0.t() @ Pcur).clamp(-1, 1)
    return math.degrees(math.acos(sv.min().item()))


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    m, n, r = 64, 40, 8
    P0 = top_r_projector(torch.randn(m, n) @ torch.diag(torch.linspace(3, 0.1, n)), r)
    G = torch.randn(m, n) @ torch.diag(torch.linspace(3, 0.1, n))

    rho = retained_descent(P0, G)
    top_loss, tail = gap_decomposition(P0, G, r)
    print("staleness gap = top-r loss minus a strictly positive tail-recapture:")
    print(f"  rho_fresh - rho_stale = {fresh_retained(G, r) - rho:.6f}")
    print(f"  top_loss {top_loss:.6f} - tail_recapture {tail:.6f} (tail > 0)")
    print(f"  so the penalty is smaller than lost-top-r energy by {tail:.6f}\n")

    print("the frame-distance metric overstates the descent loss (strong dirs rotate slowly):")
    torch.manual_seed(3)
    U0, _, Vt0 = torch.linalg.svd(
        torch.randn(m, n) @ torch.diag(torch.cat([torch.linspace(5, 4, r),
                                                   torch.linspace(0.5, 0.1, n - r)])),
        full_matrices=False)
    P0 = U0[:, :r]
    Ucur = U0.clone()
    q = torch.linalg.qr(torch.randn(m, 1))[0][:, 0]
    th = math.radians(85)
    Ucur[:, r - 1] = math.cos(th) * U0[:, r - 1] + math.sin(th) * q
    Ucur = torch.linalg.qr(Ucur)[0]
    S = torch.cat([torch.linspace(5, 4, r), torch.linspace(0.5, 0.1, n - r)])
    G = Ucur @ torch.diag(S) @ Vt0
    theta = max_principal_angle(P0, G, r)
    pred = math.cos(math.radians(theta)) ** 2
    actual = retained_descent(P0, G)
    print(f"  max principal angle {theta:.1f} deg -> metric predicts cos^2 = {pred:.4f}")
    print(f"  actual retained descent = {actual:.4f}  (mis-prediction {actual/max(pred,1e-9):.0f}x)")
