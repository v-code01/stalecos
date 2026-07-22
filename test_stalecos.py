"""Tests for the GaLore energy-weighted staleness law."""
import math

import torch

from decomposition import (fresh_retained, gap_decomposition,
                           max_principal_angle)
from staleness import (energy_weighted_cosines, retained_descent,
                       top_r_projector)

torch.set_default_dtype(torch.float64)


def _grad(m=64, n=40, seed=0, spectrum=None):
    torch.manual_seed(seed)
    s = torch.linspace(3, 0.1, n) if spectrum is None else spectrum
    return torch.randn(m, n) @ torch.diag(s)


def test_retained_equals_energy_weighted_cosines():
    P0 = top_r_projector(_grad(seed=0), 8)
    G = _grad(seed=1)
    w, cos2 = energy_weighted_cosines(P0, G)
    assert abs(retained_descent(P0, G) - (w * cos2).sum().item()) < 1e-12


def test_descent_alignment_nonnegative():
    P0 = top_r_projector(_grad(seed=0), 8)
    for seed in range(20):
        assert retained_descent(P0, _grad(seed=seed)) >= 0.0  # never ascends


def test_fresh_recompute_is_eckart_young():
    G = _grad(seed=2)
    P0 = top_r_projector(G, 8)
    assert abs(retained_descent(P0, G) - fresh_retained(G, 8)) < 1e-12  # fresh = top-r energy


def test_gap_is_top_loss_minus_tail_recapture():
    P0 = top_r_projector(_grad(seed=0), 8)
    G = _grad(seed=1)
    top_loss, tail = gap_decomposition(P0, G, 8)
    gap = fresh_retained(G, 8) - retained_descent(P0, G)
    assert abs(gap - (top_loss - tail)) < 1e-12
    assert tail > 0.0                       # tail-recapture strictly positive
    assert gap < top_loss                   # penalty strictly below lost top-r energy


def test_frame_distance_metric_understates_retention():
    torch.manual_seed(3)
    m, n, r = 64, 40, 8
    U0, _, Vt0 = torch.linalg.svd(
        torch.randn(m, n) @ torch.diag(torch.cat([torch.linspace(5, 4, r),
                                                   torch.linspace(0.5, 0.1, n - r)])),
        full_matrices=False)
    P0 = U0[:, :r]
    Ucur = U0.clone()
    q = torch.linalg.qr(torch.randn(m, 1))[0][:, 0]
    Ucur[:, r - 1] = math.cos(math.radians(85)) * U0[:, r - 1] + math.sin(math.radians(85)) * q
    Ucur = torch.linalg.qr(Ucur)[0]
    S = torch.cat([torch.linspace(5, 4, r), torch.linspace(0.5, 0.1, n - r)])
    G = Ucur @ torch.diag(S) @ Vt0
    theta = max_principal_angle(P0, G, r)
    pred = math.cos(math.radians(theta)) ** 2
    actual = retained_descent(P0, G)
    assert theta > 80.0                     # a large max principal angle
    assert actual > 0.5                     # yet retention stays high
    assert actual / pred > 50.0             # the metric understates by >50x


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
