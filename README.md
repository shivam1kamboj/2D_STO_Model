# Oscillatory Edge Modes in 2D Spin-Torque Oscillator Arrays

Python code for the paper

> S. Kamboj, R. A. Duine, B. Flebus, and H. M. Hurst, **"Oscillatory edge modes in two dimensional spin-torque oscillator arrays,"** *Phys. Rev. B* **109**, 094436 (2024).
> [doi:10.1103/PhysRevB.109.094436](https://doi.org/10.1103/PhysRevB.109.094436) · [arXiv:2307.13876](https://arxiv.org/abs/2307.13876)

Spin-torque oscillators (STOs) are dissipative magnetic devices. Gilbert damping removes energy and an injected spin current adds it, so a coupled array is described by a **non-Hermitian** effective Hamiltonian. The paper maps a 2D STO array to a 2D non-Hermitian Su–Schrieffer–Heeger (SSH) model. It computes the complex spectrum and identifies 1D edge states, in which STOs on the boundary auto-oscillate while the bulk oscillators stay inactive. Symmetry analysis shows that these edge states are not topologically protected, but they stay confined to the edge.

This repository builds the effective Hamiltonian, diagonalizes it for finite arrays, and produces the spectrum and edge-state figures.

![Real and imaginary parts of the spectrum vs. intercell coupling](docs/figures/spectrum_50x100.png)

*Re(E) and Im(E) vs. J/|J̃| for 1% and 10% vertical coupling. (a, b, e, f): 10×20 array, direct diagonalization. (c, d, g, h): 50×100 array (5000×5000 matrix), block diagonalization. Modes with Im(E) > 0 grow, meaning those oscillators auto-oscillate.*

![Edge-state probability densities](docs/figures/edge_states_10x20.png)

*|ψ|² for four amplified modes (Im E ≥ 0.09) of a 10×20 array (J = 0.2, J₂ = 0.1), from `Eigen_states/10x20_sites.py`. The weight sits on the left edge, and the density along the edge is not uniform.*

## Model

Each STO is linearized about its precessing state, giving a two-sublattice (A/B) tight-binding model on an m × 2n lattice:

| Parameter (code) | Meaning |
|---|---|
| `w` (ω) | STO precession frequency |
| `J`, `t` (J, J̃) | Alternating SSH couplings along each row |
| `J2` (J₂) | Vertical coupling between rows |
| `a`, `b` (J_S,A, J_S,B) | Injected spin current on sublattices A and B (gain) |
| `l` (α) | Gilbert damping |

The on-site terms are complex: ω + i(J_S − αω). Spin current competes with damping, which makes the Hamiltonian non-Hermitian. For the infinite lattice the bands are

E±(k) = ω − 2J₂ cos kₓ ± √( |J + J̃ e^{ik_y}|² − α²ω² ),

which is worked out in `2D_SSH_K_space.ipynb`.

## Block diagonalization for large arrays

With open boundaries the Hamiltonian is block-tridiagonal Toeplitz: identical row blocks A, coupled by B = J₂·I. The sine-transform eigenvectors of the open chain block-diagonalize it, so the spectrum is the union of

eig( A + 2 cos(kπ/(N+1)) B ),  k = 1 … N.

A 5000×5000 non-Hermitian eigenproblem therefore becomes 50 problems of size 100×100. `tests/test_fast_algorithm.py` checks this against direct diagonalization, with agreement to about 1e-14.

## Repository layout

| Path | Contents |
|---|---|
| `Hamiltonian/Hamiltonian.py` | `Hamiltonian_2DSSH(...)`, the real-space effective Hamiltonian |
| `spectrum_using_fast_diagonalization/Fast_algorithm.py` | Block diagonalization described above |
| `spectrum_using_fast_diagonalization/` | Spectra vs. coupling for 10×20, 10×80, and 50×100 arrays |
| `energy_spectrum/` | Spectra of the 1D SSH chain and small 2D arrays |
| `Eigen_states/` | Edge-state eigenvectors and densities for 10×20, 10×100, and 50×100 arrays |
| `matrix_realization/` | Visualizes the Hamiltonian's matrix structure |
| `2D_SSH_K_space.ipynb` | Analytic band structure in k-space (with animation) |
| `tests/` | Check of block diagonalization against direct diagonalization |

## Running

```bash
pip install -r requirements.txt

# from the repository root; figures are written to the current directory
PYTHONPATH=. python energy_spectrum/2D_SSH_10x10.py
PYTHONPATH=. python spectrum_using_fast_diagonalization/2D_SSH_10x20.py

python -m pytest tests/
```

The 50×100 scripts take several minutes. `Eigen_states/50x100_sites.py` does a full dense eigendecomposition of a 5000×5000 matrix.

## Notes

- **December 2026:** corrected the wavevector index in `Fast_algorithm.py` to k = 1…N (it previously ran from 0 to N−1). Because B = J₂·I is real, the change shifts only the real parts of the eigenvalues, by at most 2J₂π/(N+1) (about 0.01 for the 50×100 figure). The imaginary parts, and so the edge-state identification, are unchanged. The difference is not visible at the resolution of the figures in this repository.
- This work started as an M.S. thesis project in Prof. Hilary Hurst's group at San José State University.
