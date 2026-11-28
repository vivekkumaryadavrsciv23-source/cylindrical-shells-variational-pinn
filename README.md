# Unified Hybrid Chebyshev–Fourier Variational PINN for Isotropic Cylindrical Shells

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Academic%20Open%20Source-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Submitted%20to%20Thin--Walled%20Structures-blue.svg)]()

Official computational repository for the research treatise:  
**"A Unified Hybrid Chebyshev–Fourier Variational PINN Framework for Static Bending, Free Vibration, Modal Damping, and Buckling Instability Analysis of Homogeneous Isotropic Cylindrical Shells"**

### Authors
- **Vivek Kumar Yadav**  
  *Department of Civil Engineering, Indian Institute of Technology (BHU), Varanasi 221005, India*
- **Kshitij Kumar Yadav**  
  *Department of Civil Engineering, Indian Institute of Technology (BHU), Varanasi 221005, India*
- **Rajesh Kumar*** (*Corresponding Author*)  
  *Department of Civil Engineering, Indian Institute of Technology (BHU), Varanasi 221005, India*  
  *E-mail:* `rkumar.civ@iitbhu.ac.in`

---

## Overview

This repository provides the open-source PyTorch implementation of a unified, data-free, variational Physics-Informed Neural Network (PINN) architecture designed to solve the complete quartet of fundamental thin-shell mechanics problems (baseline shell $L = 0.40\text{ m}, R = 0.20\text{ m}, h = 3.2\text{ mm}, R/h = 62.5, Z = 238.48$):
1. **Static Radial Flexure:** Under uniform external radial pressure ($p_0 = 0.10\text{ MPa}$) with steep edge boundary layers.
2. **Multi-Modal Free Vibration:** Synchronous extraction of the first twelve resonant eigenmodes (six degenerate circumferential doublet pairs).
3. **Structural Modal Damping:** Data-free projection of an isotropic complex modulus operator ($E^* = E(1 + i\eta)$) onto converged modal fields.
4. **Elastic Bifurcation Buckling:** External lateral/hydrostatic pressure collapse and uniform axial compressive buckling under Donnell stability theory.

---

## Core Algorithmic Innovations

- **Dual-Scale Hybrid Chebyshev–Fourier Feature Embedding:**  
  Fuses minimax orthogonal Chebyshev polynomials $[T_1, T_2, T_4]$ (for smooth interior curvature without Runge oscillations) with boundary-layer Fourier wavenumber harmonics $[\cos(\beta x_c), \sin(\beta x_c), \cos(2\beta x_c)]$ ($\beta = 50.81\text{ m}^{-1}$, $\lambda_{\mathrm{BL}} = \pi/\beta \approx 61.83\text{ mm}$, $\beta/k_1 \approx 6.47$), eliminating neural spectral bias.
- **Hard-Coded Kinematic Restraints:**  
  Exact Dirichlet boundary projection for Clamped–Clamped (CC), Simply Supported (SS), Cantilever / Clamped–Free (CF), and Free–Free (FF) boundary conditions without soft penalty hyperparameter tuning.
- **Synchronous Composite Multi-Modal Eigensolver:**  
  5-term loss formulation incorporating Rayleigh quotient minimization, modal mass normalization, pairwise orthogonality, eigen-residual balance, and ascending frequency penalties, avoiding modal collapse.
- **Multi-Boundary Condition Mode Shape Morphology:**  
  Full 3D visualization and validation across CC, SS, CF, and FF edge restraints, capturing the transition from clamped edge-bending resistance to cantilever flaring and 2D ring breathing.

---

## Repository Structure

```
├── config.py                              # [Core 1] Shell geometry, material properties, and stiffness matrices
├── pinn_bending.py                        # [Core 2] Baseline static radial flexure FSDT variational PINN
├── pinn_vibration_damping.py              # [Core 3] Synchronous 12-mode free vibration & modal loss factor solver
├── pinn_buckling.py                       # [Core 4] External lateral pressure & axial compressive buckling solver
├── pinn_parametric_studies.py             # [Core 5] Parametric sweeps (materials, BCs, slenderness ratios R/h)
├── run_all_5_architectures_validation.py  # [Benchmark 1] Five-architecture ablation & Hybrid Chebyshev-Fourier suite
├── analytical_benchmark.py                # [Benchmark 2] Exact closed-form Timoshenko, Flugge, and Donnell solvers
├── validate_against_analytical.py         # [Benchmark 3] Comprehensive validation & error quantification suite
├── requirements.txt                       # Python environment dependencies
├── LICENSE                                # Academic open-source license
├── .gitignore                             # Standard git ignore file
└── README.md                              # Repository documentation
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
Solves the static flexure boundary layer problem under uniform radial pressure ($p_0 = 0.10\text{ MPa}$):
```bash
python pinn_bending.py
```

### 2. Five-Architecture Benchmark (Hybrid Chebyshev–Fourier Ablation)
Trains and compares all five PINN architectures across CC, SS, CF, and FF boundary conditions:
```bash
python run_all_5_architectures_validation.py
```

### 3. Free Vibration & Modal Damping Eigensolver
Extracts the first 12 resonant modes and computes viscoelastic loss factors:
```bash
python pinn_vibration_damping.py
```

### 4. Bifurcation Buckling Instability
Solves lateral pressure collapse and axial compressive bifurcation under Donnell stability theory:
```bash
python pinn_buckling.py
```

### 5. Parametric Studies
Executes parametric sweeps across alloys, boundary restraints, and radius-to-thickness ratios:
```bash
python pinn_parametric_studies.py
```

---

## Key Quantitative Benchmark Summary

| Mechanics Pillar | Analytical Benchmark | PINN Prediction | Error / Discrepancy |
| :--- | :--- | :--- | :--- |
| **Static Bending Peak Deflection** | $0.005651\text{ mm}$ (Timoshenko) | $0.005655\text{ mm}$ (Hybrid) | **0.0689%** ($44.2\text{ nm}$ max pointwise) |
| **Bending Span-wise RMS Error** | Analytical ODE Field | Hybrid Chebyshev–Fourier | **0.3139%** |
| **First 12 Natural Frequencies** | Flügge Dispersion Matrix | Multi-Modal PINN | **Sub-2.40%** (18/24 modes sub-1.0%) |
| **Modal Subspace Orthogonality** | $\text{MAC}_{i,j} = \delta_{ij}$ | PINN Subspace MAC | **SMAC $\ge 0.9665$** ($> 0.98$ leading 3 pairs) |
| **Modal Loss Factor ($\eta_r$)** | $\eta_r \equiv 0.002000$ (Exact) | PINN Complex Modulus | **Sub-0.02% Deviation** |
| **Lateral Buckling ($p_{\mathrm{cr}}$, SS)** | $3461.66\text{ kPa}$ ($n=5$) | Donnell Stability PINN | **0.0001%** |
| **Lateral Buckling ($p_{\mathrm{cr}}$, CC)** | $7441.30\text{ kPa}$ ($n=5$) | Donnell Stability PINN | **0.0000%** ($2.15\times$ stiffening) |
| **Hydrostatic Collapse ($p_{\mathrm{cr}}^{\mathrm{hydro}}$, SS)** | $3298.87\text{ kPa}$ ($n=5$) | Analytical / Stability Model | **$4.70\%$ below pure lateral** |
| **Axial Compressive ($N_{\mathrm{cr}}$, SS / CC)** | $6507.56 / 6547.46\text{ kN/m}$ ($m=9, n=2$) | Donnell Stability PINN | **0.0003% (SS) / 0.0008% (CC)** |

---

## License

This project is licensed under the Academic Open-Source License. See the [LICENSE](LICENSE) file for details.
