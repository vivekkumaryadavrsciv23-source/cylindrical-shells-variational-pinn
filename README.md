# Unified Variational PINN for Isotropic Cylindrical Shells

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Academic%20Open%20Source-green.svg)](LICENSE)
[![Journal](https://img.shields.io/badge/Journal-CMAME%20(Elsevier)-orange.svg)](https://www.sciencedirect.com/journal/computer-methods-in-applied-mechanics-and-engineering)

Official computational repository for the research treatise:  
**"A Unified Variational Physics-Informed Neural Network Framework for Static Bending, Free Vibration, Modal Damping, and Buckling Instability Analysis of Homogeneous Isotropic Cylindrical Shells"**  
Submitted to *Computer Methods in Applied Mechanics and Engineering* (CMAME), Elsevier.

---

## Overview

This repository provides the open-source PyTorch implementation of a unified, data-free, variational Physics-Informed Neural Network (PINN) architecture designed to solve the complete quartet of fundamental thin-shell mechanics problems:
1. **Static Radial Flexure:** Under concentrated line and distributed radial loading with steep boundary layers.
2. **Multi-Modal Free Vibration:** Synchronous extraction of the first twelve resonant eigenmodes (six degenerate circumferential doublet pairs).
3. **Structural Modal Damping:** Data-free projection of an isotropic complex modulus operator ($E^* = E(1 + i\eta)$) onto converged modal fields.
4. **Elastic Bifurcation Buckling:** External lateral/hydrostatic pressure collapse and uniform axial compressive buckling under Donnell stability theory.

---

## Core Algorithmic Innovations

- **Dual-Scale Hybrid Chebyshev–Fourier Feature Embedding:**  
  Fuses minimax orthogonal Chebyshev polynomials $[T_1, T_2, T_4]$ (for smooth interior curvature without Runge oscillations) with boundary-layer Fourier wavenumber harmonics $[\cos(\beta x_c), \sin(\beta x_c)]$ (to resolve steep boundary layers, $\lambda_{\mathrm{BL}} = \pi/\beta \approx 61.83\text{ mm}$), completely mitigating neural spectral bias.
- **Hard-Coded Kinematic Restraints:**  
  Exact Dirichlet boundary projection for Clamped–Clamped (CC), Simply Supported (SS), Cantilever / Clamped–Free (CF), and Free–Free (FF) boundary conditions without soft penalty hyperparameter tuning.
- **Synchronous Composite Multi-Modal Eigensolver:**  
  5-term loss formulation incorporating Rayleigh quotient minimization, modal mass normalization, pairwise orthogonality, eigen-residual balance, and ascending frequency penalties, avoiding modal collapse.
- **Multi-Boundary Condition Mode Shape Morphology:**  
  Full 3D visualization and validation across CC, SS, CF, and FF edge restraints, capturing the transition from clamped edge-bending resistance to cantilever flaring and 2D ring breathing.

---

## Repository Structure

```
├── config.py                           # [Core 1] Shell geometry, material properties, and stiffness matrices
├── pinn_bending.py                     # [Core 2] Static radial flexure PINN with Hybrid Chebyshev-Fourier embedding
├── pinn_vibration_damping.py           # [Core 3] Synchronous 12-mode free vibration & modal loss factor solver
├── pinn_buckling.py                    # [Core 4] External lateral pressure & axial compressive buckling solver
├── pinn_parametric_studies.py          # [Core 5] Parametric sweeps (materials, BCs, slenderness ratios R/h)
├── analytical_benchmark.py             # [Benchmark 1] Exact closed-form Timoshenko, Flugge, and Donnell solvers
├── validate_against_analytical.py      # [Benchmark 2] Comprehensive validation & error quantification suite
├── requirements.txt                    # Python environment dependencies
├── LICENSE                             # Academic open-source license
├── .gitignore                          # Standard git ignore file
└── README.md                           # Repository documentation
```

---

## Installation & Setup

### 1. Prerequisites
Ensure you have Python 3.10 or higher installed with a supported PyTorch build (CPU or CUDA).

### 2. Clone and Install Dependencies
```bash
# Clone the repository
git clone https://github.com/vivekkumaryadavrsciv23-source/cylindrical-shells-variational-pinn.git
cd cylindrical-shells-variational-pinn

# Install dependencies
pip install -r requirements.txt
```

---

## Verification & Validation

To run the analytical benchmark comparisons and verify the continuum mechanics baseline:

```bash
python validate_against_analytical.py
```

---

## Running the Solvers

### 1. Static Radial Bending (Variational Energy PINN)
Solves the static flexure boundary layer problem under concentrated radial line loading:
```bash
python pinn_bending.py
```

### 2. Free Vibration & Modal Damping Eigensolver
Extracts the first 12 resonant modes and computes viscoelastic loss factors:
```bash
python pinn_vibration_damping.py
```

### 3. Bifurcation Buckling Instability
Solves lateral pressure collapse and axial compressive bifurcation under Donnell stability theory:
```bash
python pinn_buckling.py
```

### 4. Parametric Studies
Executes parametric sweeps across alloys, boundary restraints, and radius-to-thickness ratios:
```bash
python pinn_parametric_studies.py
```

---

## Key Quantitative Benchmark Summary

| Mechanics Pillar | Analytical Benchmark | PINN Prediction | Error / Discrepancy |
| :--- | :--- | :--- | :--- |
| **Static Bending Peak Deflection** | $5.6506\ \mu\text{m}$ (Timoshenko) | $5.6545\ \mu\text{m}$ | **0.0689%** ($3.9\text{ nm}$) |
| **Bending Span-wise RMS Error** | Analytical ODE Field | Converged PINN | **0.3139%** |
| **First 12 Natural Frequencies** | Flügge Dispersion Matrix | Multi-Modal PINN | **Sub-2.40%** (18/24 sub-1.0%) |
| **Modal Subspace Orthogonality** | $\text{MAC}_{i,j} = \delta_{ij}$ | PINN Subspace MAC | **SMAC $> 0.985$** |
| **Modal Loss Factor ($\eta_r$)** | $\eta_r \equiv 0.002000$ (Exact) | PINN Complex Modulus | **Sub-0.02% Deviation** |
| **Lateral Buckling ($p_{\mathrm{cr}}$, SS)** | $3461.66\text{ kPa}$ ($n=5$) | Donnell Stability PINN | **0.0001%** |
| **Lateral Buckling ($p_{\mathrm{cr}}$, CC)** | $7441.30\text{ kPa}$ ($n=6$) | Donnell Stability PINN | **0.0000%** ($2.15\times$ stiffening) |
| **Axial Compressive ($N_{\mathrm{cr}}$, SS)** | $6507.56\text{ kN/m}$ ($m=9, n=2$) | Donnell Stability PINN | **0.0003%** |

---

## Citation

If you use this code or benchmark data in your research, please cite our paper:

```bibtex
@article{Yadav2026_CMAME_Shells,
  title   = {A Unified Variational Physics-Informed Neural Network Framework for Static Bending, Free Vibration, Modal Damping, and Buckling Instability Analysis of Homogeneous Isotropic Cylindrical Shells},
  author  = {Yadav, Vivek and Co-Authors},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  year    = {2026},
  note    = {Under Review}
}
```

---

## License

This project is licensed under the Academic Open-Source License. See the [LICENSE](LICENSE) file for details.
