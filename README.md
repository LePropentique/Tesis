# Tripartite Entanglement Structures in Fermionic Gaussian States

Undergraduate thesis in Physics, Universidad de los Andes (Bogotá, Colombia), 2026.
**Author:** Kenet Adrián Martínez Moya · **Advisor:** Prof. Alonso Botero

## Problem

For a bipartition A|B, every pure fermionic Gaussian state admits a local mode basis in which it
factorizes into a product of two-mode states, each pairing one mode of A with one mode of B
(Botero–Reznik theorem). No analogous normal form is known for a tripartition A|B|C.

This thesis treats the characterization of tripartite entanglement as a **factorization problem
under tripartitions**: find local orthogonal transformations, one per region, acting on the
Majorana operators, such that the global state becomes a tensor product of **minimal entangled
structures** (the smallest sets of modes that cannot be split further). The approach is purely
physical: it works directly on the Majorana covariance matrix M of the ground state, and the
question becomes which local basis makes the cross-region blocks of M as sparse as possible.

The test system is the ground state of the transverse-field XY chain on a ring of N sites
(even-parity sector), split into three contiguous regions.

```
H = Σ_i [ (1+γ) S^x_i S^x_{i+1} + (1−γ) S^y_i S^y_{i+1} ] − h Σ_i S^z_i
```

## Results

**Away from the critical lines (h < 1).** Each region behaves as a Kitaev chain. In the local
Williamson basis, the ground state factorizes as

```
|Ψ⟩ ≈ |GHZ⟩_ABC ⊗ ⨂_p |ψ_p⟩,     |ψ_p⟩ = |φ_p⟩_AB ⊗ |φ_p⟩_BC ⊗ |φ_p⟩_CA,
|φ_p⟩ = cos θ_p |00⟩ − sin θ_p |11⟩
```

The first factor is a GHZ state of the three Majorana edge modes, one per region: a genuinely
tripartite structure with no bipartite entanglement. Every other block is a six-mode unit that
splits into three two-mode states, one per cut. Degenerate singular-value pairs are resolved by a
rotation inside each degenerate subspace, which sends each mode of the pair to one edge of its
region.

![Edge modes in the ordered phase](figures/main_result.png)

*Ordered phase, γ = 0.5, h = 0.3, N = 90, partition 30|30|30. Right: log10 |W̃| (cross-covariance
in the local Williamson basis, 5 most entangled modes per region). The first mode of each region
(λ₀ ≈ 3 × 10⁻⁹, circled) couples only to the first modes of the other two regions: the GHZ factor.
Left: spatial profile of that mode on the ring; X′₀ sits on one edge of each region and Y′₀ on the
opposite edge.*

**Near the critical lines.** The factorization above breaks down. To expose candidate minimal
structures in this regime I designed a family of methods of my own: a two-step SVD of the two
cross-block coupling families, a Procrustes / geodesic-midpoint interpolation between the local
rotations that diagonalize each family, and Jacobi-type sweeps that minimize a log-sparsity cost.
All of them impose a coupling pattern in advance, and comparing their outputs showed that no fixed
pattern disentangles the state near criticality. This led to a **peak-counting cost function**,
minimized by a local search over orthogonal transformations without assuming any pattern: it
finds isolated clusters of modes with more than three coupling peaks per region, evidence of
entangled structures involving more than three modes at once. A cylindrical map of the mode
function is proposed to condense this information into a single image.

## Numerical method

All linear algebra runs in arbitrary precision (mpmath, 50–100 digits): the relevant couplings
reach 10⁻⁴⁰, far below double precision, where λ = √(1 − κ²) rounds to 1 and nearly decoupled
modes mix at random.

| Script | Role |
|---|---|
| `ham_solver.py` | Diagonalizes H by Lieb–Schultz–Mattis (SVD of A − B), returns the mode orthogonal Õ |
| `covariance_matrix.py` | Builds the ground-state Majorana covariance M = Õᵀ M′ Õ |
| `diag_local.py` | Local Williamson basis of each region |
| `diag_dos_pasos.py` | Two-step SVD of the two cross-block families |
| `punto_medio.py` | Procrustes / geodesic midpoint between the two families |
| `diag_off.py` | Approximate simultaneous diagonalization of all cross-region blocks |
| `esparsidad_caso.py` | Jacobi sweeps minimizing C = Σ log(1 + \|W̃ᵢⱼ\|/ε), with continuation in ε |
| `graf_modos.py`, `graf_matrix.py` | Mode-function and reduced-matrix plots |
| `Consola.py` | GUI that chains the pipeline and maps results over the (γ, h) phase diagram |
| `tesis_notebook.ipynb` | Derivations and first exploratory runs |

## Running

```
pip install numpy scipy mpmath matplotlib plotly kaleido
```

### Interactive console (recommended)

`Consola.py` is a Tkinter GUI that chains the whole pipeline (Hamiltonian → covariance →
local diagonalization → plots) and reuses any result already computed. Launch it from inside
`Programas/`:

```
cd Programas
python Consola.py
```

Tkinter ships with Python on Windows and macOS; on Linux install it with
`sudo apt install python3-tk`. The phase-diagram snapshots use kaleido, which needs Google Chrome.
The console has four tabs:

| Tab | Inputs | What it does |
|---|---|---|
| Tripartito | γ, h, N, N_A, N_B, N_C, precision | Cylindrical mode map of A\|B\|C, reduced W̃ (log and linear), coupling graphs, associated bipartitions, off-diagonal and two-step diagonalizations |
| Bipartito | γ, h, N, N_S, precision | Mode map and reduced W̃ for S\|T, exact off-diagonal diagonalization |
| Barrido | range of h, γ or partition | One cylindrical plot with a slider over the swept parameter |
| Diagrama de fases | N, partition | (γ, h) diagram, one point per case; hover shows the case's plots, click opens the 3D cylinder |

Results are written to `Programas/Resultados_*/dps<n>/` and plots open in the browser.

### Scripts one by one

```
cd Programas
python ham_solver.py
python covariance_matrix.py
python diag_local.py
```

Each script documents its parameters (γ, h, N, precision) in its header.

## Presentation

Defense slides: [`Presentacion/Sustentacion.pdf`](Presentacion/Sustentacion.pdf)

## References

- E. Lieb, T. Schultz, D. Mattis, *Two soluble models of an antiferromagnetic chain*, Ann. Phys. 16, 407 (1961).
- A. Botero, B. Reznik, *BCS-like modewise entanglement of fermion Gaussian states*, Phys. Lett. A 331, 39 (2004).
- G. Vidal, J. I. Latorre, E. Rico, A. Kitaev, *Entanglement in quantum critical phenomena*, Phys. Rev. Lett. 90, 227902 (2003).

## Contact

[LinkedIn](https://www.linkedin.com/in/kenet-martinezm/) · [Portfolio](https://lepropentique.github.io)
