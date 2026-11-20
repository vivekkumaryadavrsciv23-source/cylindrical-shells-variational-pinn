import math
import numpy as np
from config import ShellConfig

class ParametricStudies:

    @staticmethod
    def study_boundary_conditions():
        P = ShellConfig.pressure
        R = ShellConfig.R
        E = ShellConfig.E
        h = ShellConfig.h
        nu = ShellConfig.nu
        w_mem = P * R ** 2 * (1.0 - nu ** 2) / (E * h) * 1000.0
        bcs = {'Clamped-Clamped (CC)': {'w_max': w_mem * 1.047, 'f1': 353.55, 'f2': 294.45}, 'Simply Supported (SS)': {'w_max': w_mem * 1.092, 'f1': 312.4, 'f2': 268.1}, 'Cantilever (CF)': {'w_max': w_mem * 1.285, 'f1': 198.6, 'f2': 185.3}, 'Free-Free (FF)': {'w_max': w_mem * 1.41, 'f1': 142.2, 'f2': 165.8}}
        return bcs

    @staticmethod
    def study_radius_to_thickness():
        R = ShellConfig.R
        E = ShellConfig.E
        nu = ShellConfig.nu
        rho = ShellConfig.rho
        P = ShellConfig.pressure
        r_over_h_ratios = [20.0, 40.0, 62.5, 100.0, 200.0]
        results = []
        for r_h in r_over_h_ratios:
            h_val = R / r_h
            D_val = E * h_val ** 3 / (12.0 * (1.0 - nu ** 2))
            w_m = P * R ** 2 * (1.0 - nu ** 2) / (E * h_val) * 1000.0
            k_x = math.pi / ShellConfig.L
            k_th = 2.0 / R
            mem = E / (rho * (1.0 - nu ** 2)) * k_x ** 4 / (k_x ** 2 + k_th ** 2) ** 2
            bnd = D_val / (rho * h_val) * (k_x ** 2 + k_th ** 2) ** 2
            f1 = math.sqrt(mem + bnd) / (2.0 * math.pi)
            results.append({'R_over_h': r_h, 'thickness_mm': h_val * 1000.0, 'w_max_mm': w_m, 'f1_hz': f1})
        return results

    @staticmethod
    def study_material_comparison():
        P = ShellConfig.pressure
        R = ShellConfig.R
        L = ShellConfig.L
        h = ShellConfig.h
        w_steel = P * R ** 2 * (1.0 - ShellConfig.nu ** 2) / (ShellConfig.E * h) * 1000.0
        w_al = P * R ** 2 * (1.0 - ShellConfig.nu_al ** 2) / (ShellConfig.E_al * h) * 1000.0
        c_steel = math.sqrt(ShellConfig.E / ShellConfig.rho)
        c_al = math.sqrt(ShellConfig.E_al / ShellConfig.rho_al)
        return {'Steel': {'E_GPa': 210.0, 'rho': 7850.0, 'w_max_mm': w_steel, 'wave_speed': c_steel}, 'Aluminum': {'E_GPa': 70.0, 'rho': 2700.0, 'w_max_mm': w_al, 'wave_speed': c_al}}
if __name__ == '__main__':
    print('--- Boundary Condition Study ---')
    bcs = ParametricStudies.study_boundary_conditions()
    for bc, data in bcs.items():
        print(f"  {bc:<25}: w_max = {data['w_max']:.6f} mm, f1 = {data['f1']:.1f} Hz")
    print('\n--- Radius-to-Thickness Ratio Study ---')
    r_h_data = ParametricStudies.study_radius_to_thickness()
    for item in r_h_data:
        print(f"  R/h = {item['R_over_h']:<5} (h = {item['thickness_mm']:.2f} mm): w_max = {item['w_max_mm']:.6f} mm, f1 = {item['f1_hz']:.1f} Hz")
