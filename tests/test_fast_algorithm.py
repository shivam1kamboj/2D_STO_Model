"""Check the block-diagonalization shortcut against direct diagonalization.

Run from the repository root:  python -m pytest tests/
"""
import numpy as np
import pytest

from Hamiltonian.Hamiltonian import Hamiltonian_2DSSH
from spectrum_using_fast_diagonalization.Fast_algorithm import H_matrix_eigens


def _max_mismatch(a, b):
    """Largest distance from any eigenvalue in one set to its nearest match in the other."""
    return max(np.abs(a[:, None] - b[None, :]).min(axis=1).max(),
               np.abs(b[:, None] - a[None, :]).min(axis=1).max())


@pytest.mark.parametrize("J, J2, m, n, a, l", [
    (0.3, 0.10, 10, 10, 0.0, 0.0),   # Hermitian limit (no gain or damping)
    (0.3, 0.10, 10, 10, 0.2, 0.1),   # non-Hermitian
    (-0.7, 0.05, 8, 12, 0.2, 0.1),
    (1.3, 0.20, 20, 10, 0.2, 0.1),
])
def test_fast_matches_direct(J, J2, m, n, a, l):
    h = Hamiltonian_2DSSH(t=1, J=J, J2=J2, m=m, n=n, w=1, a=a, b=0, l=l)
    direct = np.linalg.eigvals(h)
    fast = H_matrix_eigens(h, m)
    assert _max_mismatch(direct, fast) < 1e-10
