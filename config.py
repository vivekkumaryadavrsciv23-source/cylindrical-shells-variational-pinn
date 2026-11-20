"""
===================================================================================================
CONFIG.PY - Global Parameters for Isotropic Cylindrical Shell Research Paper
===================================================================================================
Matches the exact geometry and benchmark conditions of Dong et al. (Engineering Structures, 2027)
Material: Homogeneous Isotropic (Structural Steel / Aluminum)
===================================================================================================
"""

import math

class ShellConfig:
    # 1. Shell Geometry (Identical to Dong et al. 2027)
    L = 0.40          # Axial length (m)
    R = 0.20          # Middle-surface radius (m)
    h = 0.0032        # Total thickness (m)
    R_over_h = R / h  # Radius-to-thickness ratio = 62.5

    # 2. Baseline Material: High-Strength Structural Steel
    E = 210.0e9       # Young's Modulus (Pa) = 210 GPa
    nu = 0.30         # Poisson's ratio
    rho = 7850.0      # Density (kg/m^3)
    eta = 0.002       # Material structural loss factor
    G = E / (2.0 * (1.0 + nu)) # Shear Modulus (~80.77 GPa)

    # Alternative Material: Aircraft-grade Aluminum (for parametric comparison)
    E_al = 70.0e9
    nu_al = 0.33
    rho_al = 2700.0
    eta_al = 0.001
    G_al = E_al / (2.0 * (1.0 + nu_al))

    # 3. Transverse Shear Correction Factor (FSDT Mindlin-Reissner)
    shear_factor = 5.0 / 6.0

    # 4. Isotropic Closed-Form Stiffness Resultants (Thickness Integrated)
    # Extensional Stiffness (A)
    A11 = (E * h) / (1.0 - nu**2)
    A22 = A11
    A12 = nu * A11
    A66 = G * h

    # Coupling Stiffness (B) - Identically Zero
    B11 = B22 = B12 = B66 = 0.0

    # Bending Rigidity (D)
    D11 = (E * h**3) / (12.0 * (1.0 - nu**2))
    D22 = D11
    D12 = nu * D11
    D66 = (G * h**3) / 12.0

    # Transverse Shear Stiffness (As)
    As44 = shear_factor * G * h
    As55 = As44

    # Inertia terms
    I0 = rho * h
    I1 = 0.0
    I2 = (rho * h**3) / 12.0

    # 5. External Load for Static Radial Bending
    pressure = 0.1e6  # Uniform radial pressure P = 0.1 MPa

    # 6. Physical Normalization Scales
    w_scale = (pressure * R**2) / (E * h)       # ~5.952e-6 m
    u_scale = w_scale * (h / L)
    psi_scale = w_scale / (L / 2.0)
    Area = 2.0 * math.pi * R * L
    U_ref = 0.5 * pressure * w_scale * Area     # True equilibrium strain energy scale (~0.150 J)
    Pi_0 = 2.0 * E * h * L * R * math.pi        # Reference energy scale from Dong et al. Eq. (60)
    J_Omega = 0.5 * math.pi * L * R             # Surface Jacobian for [-1,1]^2 domain

    # 7. Multi-Modal Loss Weights (Dong et al. Table 2)
    e_norm = 10.0
    e_orth = 25.0
    e_eig = 1.0
    e_order = 4.0
