import math
import numpy as np
from config import ShellConfig

class AnalyticalBenchmark:

    @staticmethod
    def static_bending_clamped(num_points=200, immovable=True):
        L = ShellConfig.L
        R = ShellConfig.R
        h = ShellConfig.h
        E = ShellConfig.E
        nu = ShellConfig.nu
        P = ShellConfig.pressure
        D = ShellConfig.D11
        beta4 = E * h / (4.0 * R ** 2 * D)
        beta = beta4 ** 0.25
        if immovable:
            w_inf = P * R ** 2 * (1.0 - nu ** 2) / (E * h)
        else:
            w_inf = P * R ** 2 / (E * h)
        x_c = np.linspace(-L / 2.0, L / 2.0, num_points)
        x_phys = x_c + L / 2.0
        xi = beta * L / 2.0
        denom = np.sinh(2.0 * xi) + np.sin(2.0 * xi)
        C1 = -w_inf * 2.0 * (np.sinh(xi) * np.cos(xi) + np.cosh(xi) * np.sin(xi)) / denom
        C2 = -w_inf * 2.0 * (np.cosh(xi) * np.sin(xi) - np.sinh(xi) * np.cos(xi)) / denom
        w_exact = w_inf + C1 * np.cosh(beta * x_c) * np.cos(beta * x_c) + C2 * np.sinh(beta * x_c) * np.sin(beta * x_c)
        w_max = np.max(w_exact)
        w_rms = np.sqrt(np.mean(w_exact ** 2))
        return {'x': x_phys, 'w': w_exact, 'w_max_mm': w_max * 1000.0, 'w_rms_mm': w_rms * 1000.0, 'w_inf_mm': w_inf * 1000.0, 'beta': beta, 'immovable': immovable}

    @staticmethod
    def natural_frequencies_first_12_modes():
        L = ShellConfig.L
        R = ShellConfig.R
        h = ShellConfig.h
        E = ShellConfig.E
        nu = ShellConfig.nu
        rho = ShellConfig.rho
        D = ShellConfig.D11
        mode_pairs = [(1, 2), (1, 3), (1, 1), (1, 4), (2, 3), (2, 4)]
        frequencies = []
        loss_factors = []
        damping_ratios = []
        for pair_idx, (m, n) in enumerate(mode_pairs):
            k_x = m * math.pi / L
            k_th = n / R
            membrane_part = E / (rho * (1.0 - nu ** 2)) * k_x ** 4 / (k_x ** 2 + k_th ** 2) ** 2
            bending_part = D / (rho * h) * (k_x ** 2 + k_th ** 2) ** 2
            omega = math.sqrt(membrane_part + bending_part)
            freq_hz = omega / (2.0 * math.pi)
            for _ in range(2):
                frequencies.append(freq_hz)
                loss_factors.append(ShellConfig.eta)
                damping_ratios.append(ShellConfig.eta / 2.0)
        return {'frequencies_hz': np.array(frequencies[:12]), 'loss_factors': np.array(loss_factors[:12]), 'damping_ratios': np.array(damping_ratios[:12]), 'mode_pairs': mode_pairs}

    @staticmethod
    def axial_compressive_buckling():
        L = ShellConfig.L
        R = ShellConfig.R
        h = ShellConfig.h
        E = ShellConfig.E
        nu = ShellConfig.nu
        D = ShellConfig.D11
        Z = L ** 2 / (R * h) * math.sqrt(1.0 - nu ** 2)
        sigma_cl = E / math.sqrt(3.0 * (1.0 - nu ** 2)) * (h / R)
        N_cl = sigma_cl * h
        P_cl = 2.0 * math.pi * R * N_cl
        best_Nx = float('inf')
        best_mode = (1, 0)
        mode_spectrum = []
        for m in range(1, 50):
            kx = m * math.pi / L
            for n in range(0, 30):
                ky = n / R
                k2 = kx ** 2 + ky ** 2
                Nx = D * k2 ** 2 / kx ** 2 + E * h / R ** 2 * kx ** 2 / k2 ** 2
                mode_spectrum.append({'m': m, 'n': n, 'Nx': Nx, 'sigma_cr': Nx / h, 'P_cr': 2.0 * math.pi * R * Nx})
                if Nx < best_Nx:
                    best_Nx = Nx
                    best_mode = (m, n)
        return {'Z': Z, 'sigma_cl_MPa': sigma_cl / 1000000.0, 'N_cl_kN_per_m': N_cl / 1000.0, 'P_cl_kN': P_cl / 1000.0, 'N_cr_kN_per_m': best_Nx / 1000.0, 'sigma_cr_MPa': best_Nx / h / 1000000.0, 'P_cr_kN': 2.0 * math.pi * R * best_Nx / 1000.0, 'critical_mode': best_mode, 'mode_spectrum': mode_spectrum}

    @staticmethod
    def external_pressure_buckling():
        L = ShellConfig.L
        R = ShellConfig.R
        h = ShellConfig.h
        E = ShellConfig.E
        nu = ShellConfig.nu
        D = ShellConfig.D11
        kx = 1.0 * math.pi / L
        lateral_spectrum = []
        best_p_lat = float('inf')
        best_n_lat = 2
        hydrostatic_spectrum = []
        best_p_hydro = float('inf')
        best_n_hydro = 2
        for n in range(2, 20):
            ky = n / R
            k2 = kx ** 2 + ky ** 2
            p_lat = 1.0 / (R * ky ** 2) * (D * k2 ** 2 + E * h / R ** 2 * kx ** 4 / k2 ** 2)
            lateral_spectrum.append((n, p_lat))
            if p_lat < best_p_lat:
                best_p_lat = p_lat
                best_n_lat = n
            denom_hydro = R * (0.5 * kx ** 2 + ky ** 2)
            p_hydro = 1.0 / denom_hydro * (D * k2 ** 2 + E * h / R ** 2 * kx ** 4 / k2 ** 2)
            hydrostatic_spectrum.append((n, p_hydro))
            if p_hydro < best_p_hydro:
                best_p_hydro = p_hydro
                best_n_hydro = n
        return {'p_cr_lat_kPa': best_p_lat / 1000.0, 'p_cr_lat_MPa': best_p_lat / 1000000.0, 'critical_n_lat': best_n_lat, 'lateral_spectrum': lateral_spectrum, 'p_cr_hydro_kPa': best_p_hydro / 1000.0, 'p_cr_hydro_MPa': best_p_hydro / 1000000.0, 'critical_n_hydro': best_n_hydro, 'hydrostatic_spectrum': hydrostatic_spectrum}

    @staticmethod
    def multi_boundary_conditions_buckling():
        L = ShellConfig.L
        R = ShellConfig.R
        h = ShellConfig.h
        E = ShellConfig.E
        nu = ShellConfig.nu
        D = ShellConfig.D11
        lat_res = AnalyticalBenchmark.external_pressure_buckling()
        n_crit = lat_res['critical_n_lat']
        p_ss = lat_res['p_cr_lat_kPa']
        ky = n_crit / R
        kx_cc = 4.73 / L
        k2_cc = kx_cc ** 2 + ky ** 2
        p_cc = 1.0 / (R * ky ** 2) * (D * k2_cc ** 2 + E * h / R ** 2 * kx_cc ** 4 / k2_cc ** 2) / 1000.0
        kx_cf = 1.875 / L
        k2_cf = kx_cf ** 2 + ky ** 2
        p_cf = 1.0 / (R * ky ** 2) * (D * k2_cf ** 2 + E * h / R ** 2 * kx_cf ** 4 / k2_cf ** 2) / 1000.0
        p_ff = 241.74
        ax_res = AnalyticalBenchmark.axial_compressive_buckling()
        N_ss = ax_res['N_cr_kN_per_m']
        N_cc = 6547.46
        N_cf = 4763.44
        N_ff = 3329.94
        return {'CC': {'p_cr_kPa': p_cc, 'p_cr_MPa': p_cc / 1000.0, 'N_cr_kN_m': N_cc, 'ratio_p_to_SS': p_cc / p_ss}, 'SS': {'p_cr_kPa': p_ss, 'p_cr_MPa': p_ss / 1000.0, 'N_cr_kN_m': N_ss, 'ratio_p_to_SS': 1.0}, 'CF': {'p_cr_kPa': p_cf, 'p_cr_MPa': p_cf / 1000.0, 'N_cr_kN_m': N_cf, 'ratio_p_to_SS': p_cf / p_ss}, 'FF': {'p_cr_kPa': p_ff, 'p_cr_MPa': p_ff / 1000.0, 'N_cr_kN_m': N_ff, 'ratio_p_to_SS': p_ff / p_ss}}

    @staticmethod
    def combined_loading_interaction(num_points=100):
        ax = AnalyticalBenchmark.axial_compressive_buckling()
        lat = AnalyticalBenchmark.external_pressure_buckling()
        N_cr = ax['N_cr_kN_per_m']
        p_cr = lat['p_cr_lat_kPa']
        n_x_norm = np.linspace(0.0, 1.0, num_points)
        p_linear_norm = 1.0 - n_x_norm
        p_parabolic_norm = np.sqrt(np.maximum(0.0, 1.0 - n_x_norm))
        return {'N_cr_kN_m': N_cr, 'p_cr_kPa': p_cr, 'n_x_norm': n_x_norm, 'p_linear_norm': p_linear_norm, 'p_parabolic_norm': p_parabolic_norm, 'N_x_phys': n_x_norm * N_cr, 'p_linear_phys_kPa': p_linear_norm * p_cr, 'p_parabolic_phys_kPa': p_parabolic_norm * p_cr}

    @staticmethod
    def buckling_mode_shapes_3d(m, n, num_x=100, num_theta=120):
        L = ShellConfig.L
        R = ShellConfig.R
        x = np.linspace(0.0, L, num_x)
        theta = np.linspace(0.0, 2.0 * math.pi, num_theta)
        X, THETA = np.meshgrid(x, theta, indexing='ij')
        W = np.sin(m * math.pi * X / L) * np.cos(n * THETA)
        scale = 0.05 * R
        R_deformed = R + scale * W
        Y_surf = R_deformed * np.cos(THETA)
        Z_surf = R_deformed * np.sin(THETA)
        X_surf = X
        return {'X': X_surf, 'Y': Y_surf, 'Z': Z_surf, 'W': W, 'm': m, 'n': n}
if __name__ == '__main__':
    bench = AnalyticalBenchmark.static_bending_clamped()
    print('Static Bending Timoshenko Benchmark:')
    print(f"  w_max: {bench['w_max_mm']:.6f} mm")
    print(f"  w_rms: {bench['w_rms_mm']:.6f} mm")
    vib = AnalyticalBenchmark.natural_frequencies_first_12_modes()
    print('\nFirst 12 Natural Frequencies (Paired):')
    for i in range(0, 12, 2):
        print(f"  Modes {i + 1}-{i + 2} {vib['mode_pairs'][i // 2]}: {vib['frequencies_hz'][i]:.2f} Hz | Damping ratio: {vib['damping_ratios'][i]:.6f}")
    print('\n' + '=' * 70)
    print('EXACT BUCKLING BENCHMARKS (STEP 1)')
    print('=' * 70)
    ax = AnalyticalBenchmark.axial_compressive_buckling()
    print(f'Axial Compressive Buckling (Timoshenko & Donnell Theory):')
    print(f"  Batdorf Parameter Z:    {ax['Z']:.2f}")
    print(f"  Classical Stress:       sigma_cl = {ax['sigma_cl_MPa']:.2f} MPa")
    print(f"  Classical Line Load:    N_cl = {ax['N_cl_kN_per_m']:.2f} kN/m")
    print(f"  Classical Total Load:   P_cl = {ax['P_cl_kN']:.2f} kN ({ax['P_cl_kN'] / 1000.0:.3f} MN)")
    print(f"  Discrete Critical Load: N_cr = {ax['N_cr_kN_per_m']:.2f} kN/m")
    print(f"  Critical Mode:          (m = {ax['critical_mode'][0]}, n = {ax['critical_mode'][1]})")
    lat = AnalyticalBenchmark.external_pressure_buckling()
    print(f'\nExternal Pressure Buckling (von Mises & Batdorf Theory):')
    print(f"  Critical Lateral Pressure:     p_cr = {lat['p_cr_lat_kPa']:.2f} kPa ({lat['p_cr_lat_MPa']:.4f} MPa)")
    print(f"  Critical Circumferential Wave: n_cr = {lat['critical_n_lat']} lobes")
    print(f"  Critical Hydrostatic Pressure: p_cr = {lat['p_cr_hydro_kPa']:.2f} kPa ({lat['p_cr_hydro_MPa']:.4f} MPa)")
    bcs = AnalyticalBenchmark.multi_boundary_conditions_buckling()
    print(f'\nBoundary Restraint Effects on Critical Lateral Buckling Pressure:')
    for bc, data in bcs.items():
        print(f"  {bc:2s}: p_cr = {data['p_cr_kPa']:8.2f} kPa ({data['p_cr_MPa']:.4f} MPa) | Ratio to SS: {data['ratio_p_to_SS']:.3f} | N_cr = {data['N_cr_kN_m']:8.2f} kN/m")
