"""GaLore's stale-projector descent retention is an energy-weighted sum of squared cosines
between each current gradient direction and the stale subspace, not a function of the
frame distance between the two subspaces.

GaLore (Zhao et al. 2024) saves optimizer memory by projecting the gradient onto the
top-`r` left-singular subspace of a periodically recomputed gradient. Between
recomputations the projector `P0` (an `m x r` matrix with orthonormal columns) is stale
while the true gradient rotates. The effective update is `P0 P0^T G_t`, and its one-step
descent alignment is `<G_t, P0 P0^T G_t> = ||P0^T G_t||_F^2 >= 0`, so a stale projector
never ascends.

The retained-descent fraction has an exact form. Writing the current gradient's SVD
`G_t = sum_j sigma_j u_j v_j^T` with energy weights `w_j = sigma_j^2 / ||G_t||_F^2` and
`cos^2(phi_j) = ||P0^T u_j||^2` the alignment of the j-th current singular direction with
the stale subspace,

    rho_stale = ||P0^T G_t||_F^2 / ||G_t||_F^2 = sum_j w_j cos^2(phi_j) .

This is an energy-weighted convex combination of per-direction squared cosines. It is not
the principal-angle (Grassmann) distance between the stale and current top-`r` frames, the
metric used to decide refreshes, and it can be far larger, because the high-energy
directions that dominate `rho_stale` are exactly the ones that rotate slowly.
"""
from __future__ import annotations

import torch


def top_r_projector(G, r):
    """The GaLore projector: top-r left singular vectors of G."""
    U = torch.linalg.svd(G, full_matrices=False)[0]
    return U[:, :r]


def retained_descent(P0, G):
    """rho_stale = ||P0^T G||_F^2 / ||G||_F^2, the retained-descent fraction (>= 0)."""
    return (P0.t() @ G).norm().item() ** 2 / G.norm().item() ** 2


def energy_weighted_cosines(P0, G):
    """(w_j, cos^2(phi_j)) per current singular direction; sum(w * cos2) = rho_stale."""
    U, S, _ = torch.linalg.svd(G, full_matrices=False)
    w = S ** 2 / (S ** 2).sum()
    cos2 = (P0.t() @ U).pow(2).sum(0)
    return w, cos2


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    m, n, r = 64, 40, 8
    G0 = torch.randn(m, n) @ torch.diag(torch.linspace(3, 0.1, n))
    P0 = top_r_projector(G0, r)
    G = torch.randn(m, n) @ torch.diag(torch.linspace(3, 0.1, n))

    rho = retained_descent(P0, G)
    w, cos2 = energy_weighted_cosines(P0, G)
    print("retained descent equals the energy-weighted sum of squared cosines:")
    print(f"  rho_stale = ||P0^T G||^2/||G||^2 = {rho:.6f}")
    print(f"  sum_j w_j cos^2(phi_j)          = {(w * cos2).sum().item():.6f}")
    print(f"  match to {abs(rho - (w * cos2).sum().item()):.1e}\n")

    print("descent alignment is nonnegative (a stale projector never ascends):")
    print(f"  <G, P0 P0^T G> = ||P0^T G||^2 = {(P0.t() @ G).norm().item()**2:.4f} >= 0")
