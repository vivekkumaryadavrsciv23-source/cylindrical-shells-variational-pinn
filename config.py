import math

class ShellConfig:
    L = 0.4
    R = 0.2
    h = 0.0032
    R_over_h = R / h
    E = 210000000000.0
    nu = 0.3
    rho = 7850.0
    eta = 0.002
    G = E / (2.0 * (1.0 + nu))
    E_al = 70000000000.0
    nu_al = 0.33
    rho_al = 2700.0
    eta_al = 0.001
    G_al = E_al / (2.0 * (1.0 + nu_al))
    shear_factor = 5.0 / 6.0
    A11 = E * h / (1.0 - nu ** 2)
    A22 = A11
    A12 = nu * A11
    A66 = G * h
    B11 = B22 = B12 = B66 = 0.0
    D11 = E * h ** 3 / (12.0 * (1.0 - nu ** 2))
    D22 = D11
    D12 = nu * D11
    D66 = G * h ** 3 / 12.0
    As44 = shear_factor * G * h
    As55 = As44
    I0 = rho * h
    I1 = 0.0
    I2 = rho * h ** 3 / 12.0
    pressure = 100000.0
    w_scale = pressure * R ** 2 / (E * h)
    u_scale = w_scale * (h / L)
    psi_scale = w_scale / (L / 2.0)
    Area = 2.0 * math.pi * R * L
    U_ref = 0.5 * pressure * w_scale * Area
    Pi_0 = 2.0 * E * h * L * R * math.pi
    J_Omega = 0.5 * math.pi * L * R
    e_norm = 10.0
    e_orth = 25.0
    e_eig = 1.0
    e_order = 4.0
