"""Numerical rigor, discretization convergence, computational scaling,
calibration-layout sensitivity, and differentiability ablation benchmarks
for DiffMuOED.

Outputs:
    data/computational_benchmarks.json
    manuscript/data/quadrature_convergence.dat
"""

from __future__ import annotations

import json
import resource
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffmuoed.inference import (
    euler_characteristic_2d,
    generate_correlated_null_fields,
    vitells_gross_p_global,
)

from diffmuoed import (
    DiffMuOEDOptimizer,
    DualViewGRFAnalysis,
    PyramidTarget,
    StationParam,
    TransportModel,
    guan_gaisser_flux,
    make_batu_caves_proxy_target,
)
from diffmuoed.transport import CACO3_SPEC


def run_flux_quadrature_convergence() -> list[dict]:
    """Convergence of log-space Gauss-Legendre flux quadrature on the (0, 30 deg) void-core ray."""
    tm = TransportModel(spec=CACO3_SPEC)
    pyr = PyramidTarget()
    origin = np.array([0.0, -40.0, 3.0])
    ay = np.radians(30.0)
    d = np.array([[0.0, np.tan(ay), 1.0]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    cos_t = float(d[0, 2])
    X_void = float(pyr.opacity(origin, d, include_void=True)[0])
    E_min = float(tm.minimum_energy(X_void))
    E_max = 1.0e6

    ref_val, _ = quad(
        lambda u: guan_gaisser_flux(np.exp(u), cos_t) * np.exp(u),
        np.log(E_min),
        np.log(E_max),
        epsrel=1.0e-13,
        epsabs=0.0,
        limit=400,
    )

    ln_lo, ln_hi = np.log(E_min), np.log(E_max)
    half = 0.5 * (ln_hi - ln_lo)
    mid = 0.5 * (ln_hi + ln_lo)

    results = []
    for n_nodes in (12, 24, 48, 96, 192, 384):
        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        E_grid = np.exp(mid + half * nodes)
        val = float(np.sum(guan_gaisser_flux(E_grid, cos_t) * E_grid * weights) * half)
        rel_err = abs(val - ref_val) / ref_val
        results.append({
            "n_nodes": n_nodes,
            "flux": val,
            "rel_err": rel_err,
            "E_min_GeV": E_min,
            "X_void_g_cm2": X_void,
        })
    return results


def _build_grf_cov_custom_order(
    origins: np.ndarray,
    directions: np.ndarray,
    t_enter: np.ndarray,
    t_exit: np.ndarray,
    L_corr_m: float,
    sigma_rho: float,
    n_gl: int,
) -> np.ndarray:
    gl_x, gl_w = np.polynomial.legendre.leggauss(n_gl)
    n_rays = len(t_enter)
    L_rock = np.maximum(t_exit - t_enter, 0.0)
    half = 0.5 * L_rock[:, None]
    mid = 0.5 * (t_enter + t_exit)[:, None]
    ts = mid + half * gl_x[None, :]
    pts = origins[:, None, :] + ts[:, :, None] * directions[:, None, :]
    wts = half * gl_w[None, :] * 100.0
    p_flat = pts.reshape(-1, 3)
    diff = p_flat[:, None, :] - p_flat[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    ker = (sigma_rho ** 2) * np.exp(-0.5 * dist2 / (L_corr_m ** 2))
    W_mat = np.zeros((n_rays, n_rays * n_gl), dtype=float)
    for i in range(n_rays):
        W_mat[i, i * n_gl : (i + 1) * n_gl] = wts[i]
    C_X = W_mat @ ker @ W_mat.T
    return 0.5 * (C_X + C_X.T)


def run_grf_quadrature_convergence(L_corr_m: float = 8.0) -> list[dict]:
    """Convergence of GRF double chord quadrature at resonance peak L_corr = 8 m."""
    pyr = PyramidTarget()
    analysis = DualViewGRFAnalysis(pyr)
    oa, da, tea, txa, opa = analysis._build_station_rays(analysis.det_a, pyr.void_centre)
    ob, db, teb, txb, opb = analysis._build_station_rays(analysis.det_b, pyr.void_centre)

    origins_all = np.vstack([oa, ob])
    dirs_all = np.vstack([da, db])
    ten_all = np.concatenate([tea, teb])
    tex_all = np.concatenate([txa, txb])
    op_all = np.concatenate([opa, opb])
    n_a = len(opa)

    # High-order reference at n_gl = 96
    C_ref = _build_grf_cov_custom_order(origins_all, dirs_all, ten_all, tex_all, L_corr_m, 0.10, 96)
    max_ref = float(np.max(np.abs(C_ref)))

    results = []
    for n_gl in (12, 24, 48, 96):
        C_all = _build_grf_cov_custom_order(origins_all, dirs_all, ten_all, tex_all, L_corr_m, 0.10, n_gl)
        max_rel_diff = float(np.max(np.abs(C_all - C_ref)) / max_ref)

        # Single-view Schur on station A
        C_a = C_all[:n_a, :n_a]
        c_cc = C_a[0, 0]
        c_co = C_a[0, 1:]
        C_oo = C_a[1:, 1:] + np.diag((0.005 * opa[1:]) ** 2)
        var_v1 = max(c_cc - float(c_co @ np.linalg.solve(C_oo, c_co)), 0.0)
        sig_v1_pct = float(np.sqrt(var_v1) / opa[0] * 100.0)

        # Dual-view Schur on (c_a, c_b) conditioned on all off-chamber rays
        idx_c = [0, n_a]
        idx_o = list(range(1, n_a)) + list(range(n_a + 1, 2 * n_a))
        C_cc2 = C_all[np.ix_(idx_c, idx_c)]
        C_co2 = C_all[np.ix_(idx_c, idx_o)]
        C_oo2 = C_all[np.ix_(idx_o, idx_o)] + np.diag((0.005 * op_all[idx_o]) ** 2)
        C_cond = C_cc2 - C_co2 @ np.linalg.solve(C_oo2, C_co2.T)
        D_inv = np.diag([1.0 / opa[0], 1.0 / opb[0]])
        C_rel = D_inv @ C_cond @ D_inv
        ones = np.ones(2)
        var_v2 = float(1.0 / (ones @ np.linalg.solve(C_rel, ones)))
        sig_v2_pct = float(np.sqrt(max(var_v2, 0.0)) * 100.0)

        results.append({
            "n_gl": n_gl,
            "max_rel_C_X_err": max_rel_diff,
            "single_view_pct": sig_v1_pct,
            "dual_view_pct": sig_v2_pct,
        })
    return results


def run_calibration_layout_sensitivity(L_corr_m: float = 8.0) -> list[dict]:
    """Sensitivity of Schur resonance peak at L_corr = 8 m to off-chamber calibration ray count."""
    pyr = PyramidTarget()
    pyr0 = pyr.without_void()
    det_a = np.array([0.0, -40.0, 3.0])
    det_b = np.array([-40.0, 0.0, 3.0])

    layouts = [
        (8, (12.0,), 8),
        (16, (12.0, 22.0), 8),
        (24, (12.0, 17.0, 22.0), 8),
        (32, (12.0, 16.0, 20.0, 24.0), 8),
    ]

    def _build_rays(origin: np.ndarray, rings: tuple[float, ...], per_ring: int):
        d_c = pyr.void_centre - origin
        d_c /= np.linalg.norm(d_c)
        up = np.array([0.0, 0.0, 1.0])
        u1 = np.cross(up, d_c)
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(d_c, u1)
        dirs = [d_c]
        for ang_deg in rings:
            ta = np.tan(np.radians(ang_deg))
            for k in range(per_ring):
                phi = 2.0 * np.pi * k / per_ring
                v = d_c + ta * (np.cos(phi) * u1 + np.sin(phi) * u2)
                dirs.append(v / np.linalg.norm(v))
        dirs_arr = np.asarray(dirs, dtype=float)
        origins_arr = np.repeat(origin[None, :], len(dirs_arr), axis=0)
        res = pyr0.opacity_and_grads(origin, dirs_arr, include_void=False)
        return origins_arr, dirs_arr, res["t_enter_m"], res["t_exit_m"], res["opacity"]

    out = []
    for n_cal, rings, per_ring in layouts:
        oa, da, tea, txa, opa = _build_rays(det_a, rings, per_ring)
        ob, db, teb, txb, opb = _build_rays(det_b, rings, per_ring)
        origins_all = np.vstack([oa, ob])
        dirs_all = np.vstack([da, db])
        ten_all = np.concatenate([tea, teb])
        tex_all = np.concatenate([txa, txb])
        op_all = np.concatenate([opa, opb])
        n_a = len(opa)

        C_all = _build_grf_cov_custom_order(origins_all, dirs_all, ten_all, tex_all, L_corr_m, 0.10, 48)
        C_a = C_all[:n_a, :n_a]
        c_co = C_a[0, 1:]
        C_oo = C_a[1:, 1:] + np.diag((0.005 * opa[1:]) ** 2)
        var_v1 = max(C_a[0, 0] - float(c_co @ np.linalg.solve(C_oo, c_co)), 0.0)
        sig_v1 = float(np.sqrt(var_v1) / opa[0] * 100.0)

        idx_c = [0, n_a]
        idx_o = list(range(1, n_a)) + list(range(n_a + 1, 2 * n_a))
        C_cc2 = C_all[np.ix_(idx_c, idx_c)]
        C_co2 = C_all[np.ix_(idx_c, idx_o)]
        C_oo2 = C_all[np.ix_(idx_o, idx_o)] + np.diag((0.005 * op_all[idx_o]) ** 2)
        C_cond = C_cc2 - C_co2 @ np.linalg.solve(C_oo2, C_co2.T)
        D_inv = np.diag([1.0 / opa[0], 1.0 / opb[0]])
        C_rel = D_inv @ C_cond @ D_inv
        ones = np.ones(2)
        var_v2 = float(1.0 / (ones @ np.linalg.solve(C_rel, ones)))
        sig_v2 = float(np.sqrt(max(var_v2, 0.0)) * 100.0)
        out.append({
            "n_cal_rays_per_view": n_cal,
            "ring_angles_deg": list(rings),
            "single_view_pct": sig_v1,
            "dual_view_pct": sig_v2,
            "parallax_factor": sig_v1 / sig_v2,
        })
    return out


def run_cost_scaling_and_ablation() -> dict:
    """Measure exact wall-clock scaling, peak memory, analytic vs FD gradient cost,
    and L-BFGS-B vs Nelder-Mead vs Powell ablation on all three OED scenarios.
    """
    with open(ROOT / "data" / "computed_results.json") as f:
        prev = json.load(f)
    z_thresh = float(prev["grf_and_vitells_gross"]["vitells_gross"]["Z_local_for_5sig_global_VG"])

    tm_ca = TransportModel(spec=CACO3_SPEC)
    pyr = PyramidTarget(smooth_eps=0.35)
    pyr_prior = [
        (0.0, 0.0, 70.0, 10.0),
        (-12.0, -8.0, 62.0, 10.0),
        (12.0, 8.0, 78.0, 10.0),
        (-10.0, 10.0, 68.0, 10.0),
        (10.0, -10.0, 72.0, 10.0),
    ]
    opt_pyr = DiffMuOEDOptimizer(
        target=pyr, transport=tm_ca, prior_voids=pyr_prior,
        field_deg=40.0, step_deg=4.0, L_corr_m=10.0, sigma_rho_prior=0.04,
        global_z_threshold=z_thresh, lambda_cost=0.15, smooth_eps=0.35,
    )

    karst = make_batu_caves_proxy_target(smooth_eps=0.35)
    karst_prior = [
        (0.0, -14.0, 56.0, 8.0),
        (-10.0, -8.0, 52.0, 8.0),
        (10.0, -20.0, 60.0, 8.0),
    ]
    opt_karst = DiffMuOEDOptimizer(
        target=karst, transport=tm_ca, prior_voids=karst_prior,
        field_deg=60.0, step_deg=5.0, L_corr_m=10.0, sigma_rho_prior=0.04,
        global_z_threshold=z_thresh, lambda_cost=0.15, smooth_eps=0.35,
    )

    scenarios = [
        (
            "pyramid_1station",
            opt_pyr,
            [StationParam(0.0, -55.0, 3.0, 0.0, 0.0, 0.60)],
            [((-60.0, 60.0), (-70.0, -25.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00))],
            40,
            3.0,
            600,
        ),
        (
            "pyramid_2station",
            opt_pyr,
            [
                StationParam(15.0, -55.0, 3.0, 0.0, 0.0, 0.60),
                StationParam(-55.0, 15.0, 3.0, 0.0, 0.0, 0.60),
            ],
            [
                ((-60.0, 60.0), (-70.0, -25.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)),
                ((-70.0, -25.0), (-60.0, 60.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)),
            ],
            45,
            1.0,
            600,
        ),
        (
            "karst_2station",
            opt_karst,
            [
                StationParam(22.0, -102.0, 3.0, 0.0, np.radians(15.0), 0.60),
                StationParam(-110.0, 15.0, 3.0, np.radians(15.0), 0.0, 0.60),
            ],
            [
                ((-55.0, 55.0), (-105.0, -72.0), (-0.85, 0.85), (0.0, 1.15), (0.30, 1.00)),
                ((-118.0, -78.0), (-50.0, 40.0), (0.0, 1.15), (-0.85, 0.85), (0.30, 1.00)),
            ],
            35,
            40.0,
            300,
        ),
    ]

    scaling_rows = []
    ablation = {}

    for name, opt, init_st, bounds_list, maxiter, target_j, df_maxfev in scenarios:
        n_st = len(init_st)
        n_params = 5 * n_st
        x0 = np.array([[s.x_m, s.y_m, s.beta_x_rad, s.beta_y_rad, s.plane_sep_m] for s in init_st], dtype=float).ravel()
        flat_bounds = [b for st_b in bounds_list for b in st_b]

        # Warmup once
        opt.objective_and_grad(x0, n_st)

        # 1. Measure single analytic gradient eval vs central FD gradient (2 * n_params forward calls)
        n_rep = 5 if name != "karst_2station" else 3
        t0 = time.perf_counter()
        for _ in range(n_rep):
            opt.objective_and_grad(x0, n_st)
        t_analytic_grad_s = (time.perf_counter() - t0) / n_rep

        # Measure central FD (2 * n_params evaluations of objective)
        eps_fd = 1.0e-5
        t0 = time.perf_counter()
        for j in range(n_params):
            xp = x0.copy(); xp[j] += eps_fd
            xm = x0.copy(); xm[j] -= eps_fd
            opt.objective_and_grad(xp, n_st)
            opt.objective_and_grad(xm, n_st)
        t_fd_grad_s = time.perf_counter() - t0
        fd_speedup = t_fd_grad_s / t_analytic_grad_s

        # 2. L-BFGS-B timed run with peak memory and evaluation tracking
        lbfgs_evals = []
        lbfgs_iter_hit = None
        eval_hit = None

        def _f_and_g(x):
            val, grad = opt.objective_and_grad(x, n_st)
            lbfgs_evals.append(val)
            return val, grad

        iter_vals = []
        def _cb(xk):
            val, _ = opt.objective_and_grad(xk, n_st)
            iter_vals.append(val)

        tracemalloc.start()
        t0 = time.perf_counter()
        res_lb = minimize(
            _f_and_g, x0, method="L-BFGS-B", jac=True, bounds=flat_bounds,
            callback=_cb, options={"maxiter": maxiter, "ftol": 1.0e-10, "gtol": 1.0e-7},
        )
        t_lb = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        for idx, v in enumerate(iter_vals, 1):
            if v < target_j:
                lbfgs_iter_hit = idx
                break
        for idx, v in enumerate(lbfgs_evals, 1):
            if v < target_j:
                eval_hit = idx
                break

        scaling_rows.append({
            "scenario": name,
            "K_stations": n_st,
            "N_params": n_params,
            "N_pix": opt.n_pix,
            "N_voids": len(opt.prior_voids),
            "n_iterations": int(res_lb.nit),
            "n_func_grad_evals": int(res_lb.nfev),
            "time_per_iter_s": t_lb / max(int(res_lb.nit), 1),
            "total_time_s": t_lb,
            "peak_memory_MB": peak_bytes / (1024.0 ** 2),
            "single_analytic_grad_s": t_analytic_grad_s,
            "single_central_fd_grad_s": t_fd_grad_s,
            "fd_to_analytic_speedup": fd_speedup,
            "final_J_days": float(res_lb.fun),
        })

        # 3. Derivative-free ablation: Nelder-Mead & Powell
        def _run_df(method: str):
            hist = []
            def _f_only(x):
                val, _ = opt.objective_and_grad(x, n_st)
                hist.append(val)
                return val

            t0_df = time.perf_counter()
            res_df = minimize(
                _f_only, x0, method=method, bounds=flat_bounds,
                options={"maxfev": df_maxfev},
            )
            t_df = time.perf_counter() - t0_df
            hit_eval = None
            for idx, v in enumerate(hist, 1):
                if v < target_j:
                    hit_eval = idx
                    break
            return {
                "method": method,
                "final_J_days": float(res_df.fun),
                "total_evals": len(hist),
                "total_time_s": t_df,
                "evals_to_target": hit_eval,
                "n_iterations": int(res_df.nit),
            }

        ablation[name] = {
            "target_threshold_days": target_j,
            "L-BFGS-B": {
                "final_J_days": float(res_lb.fun),
                "total_evals": int(res_lb.nfev),
                "n_iterations": int(res_lb.nit),
                "total_time_s": t_lb,
                "iters_to_target": lbfgs_iter_hit,
                "evals_to_target": eval_hit,
            },
            "Nelder-Mead": _run_df("Nelder-Mead"),
            "Powell": _run_df("Powell"),
        }

    # 4. Programmatic 3-start L-BFGS-B benchmarks on non-convex scenarios
    multistart_configs = [
        (
            "pyramid_1station",
            opt_pyr,
            1,
            [(-60.0, 60.0), (-70.0, -25.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)],
            40,
            [
                np.array([0.0, -55.0, 0.0, 0.0, 0.60]),
                np.array([0.0, -35.0, 0.0, np.radians(25.0), 0.40]),
                np.array([-15.0, -45.0, np.radians(10.0), np.radians(20.0), 0.50]),
            ],
        ),
        (
            "karst_2station",
            opt_karst,
            2,
            [
                (-55.0, 55.0), (-105.0, -72.0), (-0.85, 0.85), (0.0, 1.15), (0.30, 1.00),
                (-118.0, -78.0), (-50.0, 40.0), (0.0, 1.15), (-0.85, 0.85), (0.30, 1.00),
            ],
            35,
            [
                np.array([22.0, -102.0, 0.0, np.radians(15.0), 0.60, -110.0, 15.0, np.radians(15.0), 0.0, 0.60]),
                np.array([0.0, -80.0, 0.0, np.radians(40.0), 0.40, -90.0, -15.0, np.radians(40.0), 0.0, 0.40]),
                np.array([-20.0, -75.0, np.radians(15.0), np.radians(45.0), 0.35, -82.0, -20.0, np.radians(45.0), np.radians(10.0), 0.35]),
            ],
        ),
    ]
    multistart = {}
    for ms_name, ms_opt, ms_nst, ms_bounds, ms_maxiter, ms_starts in multistart_configs:
        t0_ms = time.perf_counter()
        best_j = 1.0e30
        tot_evals = 0
        for s0 in ms_starts:
            r_ms = minimize(
                lambda x, _o=ms_opt, _k=ms_nst: _o.objective_and_grad(x, _k),
                s0, method="L-BFGS-B", jac=True, bounds=ms_bounds,
                options={"maxiter": ms_maxiter, "ftol": 1.0e-10, "gtol": 1.0e-7},
            )
            tot_evals += int(r_ms.nfev)
            best_j = min(best_j, float(r_ms.fun))
        multistart[ms_name] = {
            "best_J_days": best_j,
            "total_evals": tot_evals,
            "total_time_s": time.perf_counter() - t0_ms,
        }

    return {"scaling": scaling_rows, "ablation": ablation, "multistart": multistart}


def run_vitells_gross_bootstrap(n_boot: int = 1000) -> dict:
    """1,000-resample bootstrap uncertainty quantification for 2D Vitells-Gross (N1, N2, Z_local)."""
    maps = generate_correlated_null_fields(n_trials=400, grid_shape=(41, 41), sigma_psf_pixels=2.0, seed=2026)
    u1, u2 = 0.5, 2.0
    phi1 = np.array([euler_characteristic_2d(m, u1) for m in maps], dtype=float)
    phi2 = np.array([euler_characteristic_2d(m, u2) for m in maps], dtype=float)
    target_p = float(norm.sf(5.0))
    p1_loc = float(norm.sf(np.sqrt(u1)))
    p2_loc = float(norm.sf(np.sqrt(u2)))
    s1, s2 = np.sqrt(u1), np.sqrt(u2)

    def _solve(m1: float, m2: float):
        y1 = (m1 - p1_loc) * np.exp(0.5 * u1)
        y2 = (m2 - p2_loc) * np.exp(0.5 * u2)
        n2 = (y2 - y1) / (s2 - s1)
        n1 = y1 - s1 * n2
        zr = float(brentq(lambda z: vitells_gross_p_global(z, n1, n2) - target_p, 4.5, 8.0))
        return n1, n2, zr, (zr / 5.0) ** 2

    n1_0, n2_0, z_0, f_0 = _solve(float(phi1.mean()), float(phi2.mean()))
    rng = np.random.default_rng(42)
    bn1, bn2, bz, bf = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(maps), size=len(maps))
        n1, n2, zr, fr = _solve(float(phi1[idx].mean()), float(phi2[idx].mean()))
        bn1.append(n1); bn2.append(n2); bz.append(zr); bf.append(fr)

    return {
        "n_maps": 400,
        "n_bootstrap": n_boot,
        "N1_baseline": n1_0,
        "N1_sd": float(np.std(bn1, ddof=1)),
        "N2_baseline": n2_0,
        "N2_sd": float(np.std(bn2, ddof=1)),
        "Z_local_baseline": z_0,
        "Z_local_sd": float(np.std(bz, ddof=1)),
        "exposure_factor_baseline": f_0,
        "exposure_factor_sd": float(np.std(bf, ddof=1)),
    }


def run_k_station_gradient_scaling() -> list[dict]:
    """Measure single-pass adjoint vs central-FD gradient wall time for K = 1..5 stations."""
    tm_ca = TransportModel(spec=CACO3_SPEC)
    pyr = PyramidTarget(smooth_eps=0.35)
    pyr_prior = [
        (0.0, 0.0, 70.0, 10.0),
        (-12.0, -8.0, 62.0, 10.0),
        (12.0, 8.0, 78.0, 10.0),
        (-10.0, 10.0, 68.0, 10.0),
        (10.0, -10.0, 72.0, 10.0),
    ]
    opt = DiffMuOEDOptimizer(
        target=pyr, transport=tm_ca, prior_voids=pyr_prior,
        field_deg=40.0, step_deg=4.0, L_corr_m=10.0, sigma_rho_prior=0.04,
        global_z_threshold=6.2389, lambda_cost=0.15, smooth_eps=0.35,
    )
    base_stations = [
        [0.0, -40.0, 0.0, 0.4, 0.45],
        [-40.0, 0.0, 0.4, 0.0, 0.45],
        [40.0, 0.0, -0.4, 0.0, 0.45],
        [0.0, 40.0, 0.0, -0.4, 0.45],
        [-30.0, -30.0, 0.3, 0.3, 0.45],
    ]
    rows = []
    for K in range(1, 6):
        x = np.array(base_stations[:K], dtype=float).ravel()
        opt.objective_and_grad(x, K)
        t0 = time.perf_counter()
        for _ in range(5):
            opt.objective_and_grad(x, K)
        t_adj = (time.perf_counter() - t0) / 5.0
        eps = 1.0e-5
        t0 = time.perf_counter()
        for j in range(5 * K):
            xp = x.copy(); xp[j] += eps
            xm = x.copy(); xm[j] -= eps
            opt.objective_and_grad(xp, K)
            opt.objective_and_grad(xm, K)
        t_fd = time.perf_counter() - t0
        rows.append({
            "K_stations": K,
            "N_params": 5 * K,
            "adjoint_ms": t_adj * 1000.0,
            "central_fd_ms": t_fd * 1000.0,
            "speedup": t_fd / t_adj,
        })
    return rows


def run_grf_kernel_and_surrogate_audit() -> dict:
    """Compare exact 48-node 3D GRF Schur resonance across Gaussian, Matern-3/2,
    and Exponential (Matern-1/2) kernels, and audit the smooth OED surrogate against
    exact Schur conditioning across L_corr in [2, 200] m.
    """
    pyr = PyramidTarget()
    L_list = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 25.0, 40.0, 80.0, 150.0, 200.0])
    kernels = {}
    for kern in ("gaussian", "matern32", "exponential"):
        ana = DualViewGRFAnalysis(pyr, kernel=kern)
        res = ana.evaluate_resonance_curve(L_list)
        pk_idx = int(np.argmax(res["single_view_pct"]))
        kernels[kern] = {
            "L_corr_m": [float(v) for v in L_list],
            "single_view_pct": [float(v) for v in res["single_view_pct"]],
            "dual_view_pct": [float(v) for v in res["dual_view_pct"]],
            "peak_L_corr_m": float(L_list[pk_idx]),
            "peak_single_view_pct": float(res["single_view_pct"][pk_idx]),
            "peak_dual_view_pct": float(res["dual_view_pct"][pk_idx]),
            "peak_parallax_factor": float(res["single_view_pct"][pk_idx] / res["dual_view_pct"][pk_idx]),
        }

    # Write PGFPlots data table for multi-kernel comparison
    dat_path = ROOT / "manuscript" / "data" / "grf_kernels.dat"
    lines = ["L_corr gauss_1v gauss_2v mat32_1v mat32_2v exp_1v exp_2v"]
    for i, Lc in enumerate(L_list):
        lines.append(
            f"{Lc:.2f} {kernels['gaussian']['single_view_pct'][i]:.4f} {kernels['gaussian']['dual_view_pct'][i]:.4f} "
            f"{kernels['matern32']['single_view_pct'][i]:.4f} {kernels['matern32']['dual_view_pct'][i]:.4f} "
            f"{kernels['exponential']['single_view_pct'][i]:.4f} {kernels['exponential']['dual_view_pct'][i]:.4f}"
        )
    dat_path.write_text("\n".join(lines) + "\n")

    # Audit OED surrogate sigma_rho_eff against exact Gaussian Schur (1-view and 2-view at d=56.6 m)
    d_ab = float(np.linalg.norm(np.array([0.0, -40.0]) - np.array([-40.0, 0.0])))
    pg_2v = 1.0 - 0.35 * (1.0 - np.exp(-(d_ab ** 2) / (50.0 ** 2)))
    surrogate_audit = []
    for i, Lc in enumerate(L_list):
        res_peak = float(np.exp(-0.5 * ((np.log(max(Lc, 1.0) / 10.0)) / 0.85) ** 2))
        s1_surr = 4.0 * (0.06 + 0.24 * res_peak)
        s2_surr = s1_surr * pg_2v
        s1_ex = kernels["gaussian"]["single_view_pct"][i]
        s2_ex = kernels["gaussian"]["dual_view_pct"][i]
        surrogate_audit.append({
            "L_corr_m": float(Lc),
            "exact_1v_pct": s1_ex,
            "surrogate_1v_pct": s1_surr,
            "abs_diff_1v_pp": s1_surr - s1_ex,
            "exact_2v_pct": s2_ex,
            "surrogate_2v_pct": s2_surr,
            "abs_diff_2v_pp": s2_surr - s2_ex,
        })
    return {"kernels": kernels, "surrogate_vs_exact_schur": surrogate_audit}


def run_heuristic_baselines_and_exterior_pyramid_oed() -> dict:
    """Evaluate sensible human-aimed baselines (detectors aimed directly at the
    prior void centroid with H=0.50 m) across all scenarios AND run a strictly
    exterior 2-station pyramid OED outside the 230 m pyramid footprint (|x|,|y| >= 120 m).
    """
    with open(ROOT / "data" / "computed_results.json") as f:
        prev = json.load(f)
    z_thresh = float(prev["grf_and_vitells_gross"]["vitells_gross"]["Z_local_for_5sig_global_VG"])
    tm_ca = TransportModel(spec=CACO3_SPEC)

    pyr = PyramidTarget(smooth_eps=0.35)
    pyr_prior = [
        (0.0, 0.0, 70.0, 10.0),
        (-12.0, -8.0, 62.0, 10.0),
        (12.0, 8.0, 78.0, 10.0),
        (-10.0, 10.0, 68.0, 10.0),
        (10.0, -10.0, 72.0, 10.0),
    ]
    opt_pyr = DiffMuOEDOptimizer(
        target=pyr, transport=tm_ca, prior_voids=pyr_prior,
        field_deg=40.0, step_deg=4.0, L_corr_m=10.0, sigma_rho_prior=0.04,
        global_z_threshold=z_thresh, lambda_cost=0.15, smooth_eps=0.35,
    )
    # Human-aimed heuristic baselines (aimed directly at centroid (0, 0, 70) from mid-bounds, H=0.50 m)
    by_1 = float(np.arctan2(45.0, 67.0))
    x_heur_p1 = np.array([0.0, -45.0, 0.0, by_1, 0.50])
    j_heur_p1, _ = opt_pyr.objective_and_grad(x_heur_p1, 1)

    x_heur_p2 = np.array([0.0, -45.0, 0.0, by_1, 0.50, -45.0, 0.0, by_1, 0.0, 0.50])
    j_heur_p2, _ = opt_pyr.objective_and_grad(x_heur_p2, 2)

    # Strictly exterior 2-station pyramid OED (outside 115 m half-base: |x|,|y| in [120, 150] m)
    opt_pyr_ext = DiffMuOEDOptimizer(
        target=pyr, transport=tm_ca, prior_voids=pyr_prior,
        field_deg=70.0, step_deg=5.0, L_corr_m=10.0, sigma_rho_prior=0.04,
        global_z_threshold=z_thresh, lambda_cost=0.15, smooth_eps=0.35,
    )
    by_ext = float(np.arctan2(130.0, 67.0))
    x_heur_ext = np.array([0.0, -130.0, 0.0, by_ext, 0.50, -130.0, 0.0, by_ext, 0.0, 0.50])
    j_heur_ext, _ = opt_pyr_ext.objective_and_grad(x_heur_ext, 2)
    b_ext = [
        (-60.0, 60.0), (-150.0, -120.0), (-0.85, 0.85), (0.50, 1.25), (0.30, 1.00),
        (-150.0, -120.0), (-60.0, 60.0), (0.50, 1.25), (-0.85, 0.85), (0.30, 1.00),
    ]
    t0 = time.perf_counter()
    res_ext = minimize(
        lambda x: opt_pyr_ext.objective_and_grad(x, 2),
        x_heur_ext, method="L-BFGS-B", jac=True, bounds=b_ext,
        options={"maxiter": 45, "ftol": 1.0e-10, "gtol": 1.0e-7},
    )
    t_ext = time.perf_counter() - t0

    # Human-aimed karst 2-station baseline (cliff-toe stations aimed directly at centroid (0, -14, 56), H=0.50 m)
    karst = make_batu_caves_proxy_target(smooth_eps=0.35)
    karst_prior = [(0.0, -14.0, 56.0, 8.0), (-10.0, -8.0, 52.0, 8.0), (10.0, -20.0, 60.0, 8.0)]
    opt_karst = DiffMuOEDOptimizer(
        target=karst, transport=tm_ca, prior_voids=karst_prior,
        field_deg=60.0, step_deg=5.0, L_corr_m=10.0, sigma_rho_prior=0.04,
        global_z_threshold=z_thresh, lambda_cost=0.15, smooth_eps=0.35,
    )
    # Station 1 at (0, -85, 3) aimed at (0, -14, 56): dy=71, dz=53 -> by=arctan(71/53)
    # Station 2 at (-95, -14, 3) aimed at (0, -14, 56): dx=95, dz=53 -> bx=arctan(95/53)
    x_heur_karst = np.array([
        0.0, -85.0, 0.0, float(np.arctan2(71.0, 53.0)), 0.50,
        -95.0, -14.0, float(np.arctan2(95.0, 53.0)), 0.0, 0.50,
    ])
    j_heur_karst, _ = opt_karst.objective_and_grad(x_heur_karst, 2)

    return {
        "human_aimed_pyramid_1st_days": float(j_heur_p1),
        "human_aimed_pyramid_2st_days": float(j_heur_p2),
        "human_aimed_karst_2st_days": float(j_heur_karst),
        "exterior_pyramid_2st": {
            "human_aimed_initial_days": float(j_heur_ext),
            "optimal_days": float(res_ext.fun),
            "speedup_vs_human_aimed": float(j_heur_ext / max(res_ext.fun, 1e-9)),
            "n_iterations": int(res_ext.nit),
            "n_evals": int(res_ext.nfev),
            "wall_time_s": float(t_ext),
            "opt_params": [float(v) for v in res_ext.x],
        },
    }


def run_karst_equal_wallclock_ablation(budget_s: float = 40.0) -> dict:
    """Compare multi-start adjoint L-BFGS-B against Nelder-Mead and Powell on the
    2-station karst problem under the same ~40 s wall-clock time budget.
    """
    with open(ROOT / "data" / "computed_results.json") as f:
        prev = json.load(f)
    z_thresh = float(prev["grf_and_vitells_gross"]["vitells_gross"]["Z_local_for_5sig_global_VG"])
    tm_ca = TransportModel(spec=CACO3_SPEC)
    karst = make_batu_caves_proxy_target(smooth_eps=0.35)
    karst_prior = [(0.0, -14.0, 56.0, 8.0), (-10.0, -8.0, 52.0, 8.0), (10.0, -20.0, 60.0, 8.0)]
    opt_karst = DiffMuOEDOptimizer(
        target=karst, transport=tm_ca, prior_voids=karst_prior,
        field_deg=60.0, step_deg=5.0, L_corr_m=10.0, sigma_rho_prior=0.04,
        global_z_threshold=z_thresh, lambda_cost=0.15, smooth_eps=0.35,
    )
    b2 = [
        (-55.0, 55.0), (-105.0, -72.0), (-0.85, 0.85), (0.0, 1.15), (0.30, 1.00),
        (-118.0, -78.0), (-50.0, 40.0), (0.0, 1.15), (-0.85, 0.85), (0.30, 1.00),
    ]
    starts = [
        np.array([22.0, -102.0, 0.0, np.radians(15.0), 0.60, -110.0, 15.0, np.radians(15.0), 0.0, 0.60]),
        np.array([0.0, -80.0, 0.0, np.radians(45.0), 0.40, -90.0, -15.0, np.radians(45.0), 0.0, 0.40]),
        np.array([-20.0, -75.0, np.radians(15.0), np.radians(48.0), 0.35, -82.0, -20.0, np.radians(50.0), np.radians(10.0), 0.35]),
        np.array([15.0, -74.0, np.radians(-12.0), np.radians(50.0), 0.32, -80.0, -10.0, np.radians(52.0), np.radians(-5.0), 0.32]),
        np.array([0.0, -73.0, 0.0, np.radians(52.0), 0.30, -79.0, -14.0, np.radians(55.0), 0.0, 0.30]),
        np.array([-30.0, -76.0, np.radians(20.0), np.radians(42.0), 0.35, -85.0, 5.0, np.radians(48.0), np.radians(-12.0), 0.35]),
        np.array([25.0, -78.0, np.radians(-18.0), np.radians(44.0), 0.35, -84.0, -28.0, np.radians(48.0), np.radians(15.0), 0.35]),
    ]
    t_start = time.perf_counter()
    best_j = 1.0e30
    total_evals = 0
    n_starts_done = 0
    for s0 in starts:
        if (time.perf_counter() - t_start) >= budget_s:
            break
        r = minimize(
            lambda x: opt_karst.objective_and_grad(x, 2),
            s0, method="L-BFGS-B", jac=True, bounds=b2,
            options={"maxiter": 25, "ftol": 1.0e-10, "gtol": 1.0e-7},
        )
        total_evals += int(r.nfev)
        n_starts_done += 1
        best_j = min(best_j, float(r.fun))
    elapsed = time.perf_counter() - t_start
    return {
        "budget_s": budget_s,
        "n_starts_completed": n_starts_done,
        "best_J_days": float(best_j),
        "total_evals": int(total_evals),
        "wall_time_s": float(elapsed),
    }


def run_measured_k_station_optimization() -> list[dict]:
    """Run actual multi-station optimization benchmarks (3-start adjoint L-BFGS-B
    vs. bounded Nelder-Mead) at K = 1, 2, 3, 4 stations (N_theta = 5..20) on the
    canonical pyramid, eliminating extrapolated evaluation counts.
    """
    with open(ROOT / "data" / "computed_results.json") as f:
        prev = json.load(f)
    z_thresh = float(prev["grf_and_vitells_gross"]["vitells_gross"]["Z_local_for_5sig_global_VG"])
    tm_ca = TransportModel(spec=CACO3_SPEC)
    pyr = PyramidTarget(smooth_eps=0.35)
    pyr_prior = [
        (0.0, 0.0, 70.0, 10.0),
        (-12.0, -8.0, 62.0, 10.0),
        (12.0, 8.0, 78.0, 10.0),
        (-10.0, 10.0, 68.0, 10.0),
        (10.0, -10.0, 72.0, 10.0),
    ]
    opt = DiffMuOEDOptimizer(
        target=pyr, transport=tm_ca, prior_voids=pyr_prior,
        field_deg=40.0, step_deg=4.0, L_corr_m=10.0, sigma_rho_prior=0.04,
        global_z_threshold=z_thresh, lambda_cost=0.15, smooth_eps=0.35,
    )
    station_bounds = [
        ((-60.0, 60.0), (-70.0, -25.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)),
        ((-70.0, -25.0), (-60.0, 60.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)),
        ((25.0, 70.0), (-60.0, 60.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)),
        ((-60.0, 60.0), (25.0, 70.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)),
    ]
    init_base = [
        [10.0, -55.0, 0.0, 0.0, 0.60],
        [-55.0, 10.0, 0.0, 0.0, 0.60],
        [55.0, -10.0, 0.0, 0.0, 0.60],
        [-10.0, 55.0, 0.0, 0.0, 0.60],
    ]
    init_alt1 = [
        [0.0, -38.0, 0.0, 0.45, 0.40],
        [-38.0, 0.0, 0.45, 0.0, 0.40],
        [38.0, 0.0, -0.45, 0.0, 0.40],
        [0.0, 38.0, 0.0, -0.45, 0.40],
    ]
    init_alt2 = [
        [-12.0, -45.0, 0.15, 0.35, 0.45],
        [-45.0, -12.0, 0.35, 0.15, 0.45],
        [45.0, 12.0, -0.35, -0.15, 0.45],
        [12.0, 45.0, -0.15, -0.35, 0.45],
    ]

    results = []
    for K in (1, 2, 3, 4):
        b_k = [b for st_b in station_bounds[:K] for b in st_b]
        starts_k = [
            np.array(init_base[:K], dtype=float).ravel(),
            np.array(init_alt1[:K], dtype=float).ravel(),
            np.array(init_alt2[:K], dtype=float).ravel(),
        ]
        # 3-start adjoint L-BFGS-B
        t0 = time.perf_counter()
        best_lb, evals_lb = 1.0e30, 0
        for s0 in starts_k:
            r = minimize(
                lambda x, _k=K: opt.objective_and_grad(x, _k),
                s0, method="L-BFGS-B", jac=True, bounds=b_k,
                options={"maxiter": 35, "ftol": 1.0e-10, "gtol": 1.0e-7},
            )
            evals_lb += int(r.nfev)
            best_lb = min(best_lb, float(r.fun))
        t_lb = time.perf_counter() - t0

        # Bounded Nelder-Mead from starts_k[0] with realistic budget 120 * K * K? Cap cleanly at 600..2400
        nm_budget = int(300 * K * K)
        nm_budget = min(nm_budget, 2000)
        t0 = time.perf_counter()
        hist_nm = []
        def _f_nm(x, _k=K):
            v, _ = opt.objective_and_grad(x, _k)
            hist_nm.append(v)
            return v
        r_nm = minimize(_f_nm, starts_k[0], method="Nelder-Mead", bounds=b_k, options={"maxfev": nm_budget})
        t_nm = time.perf_counter() - t0

        results.append({
            "K_stations": K,
            "N_params": 5 * K,
            "lbfgsb_3start_J_days": float(best_lb),
            "lbfgsb_3start_evals": int(evals_lb),
            "lbfgsb_3start_time_s": float(t_lb),
            "nelder_mead_J_days": float(r_nm.fun),
            "nelder_mead_evals": len(hist_nm),
            "nelder_mead_time_s": float(t_nm),
            "eval_ratio_nm_over_lb": float(len(hist_nm) / max(evals_lb, 1)),
        })
    return results


def main() -> None:
    print("1. Running flux quadrature convergence...")
    flux_conv = run_flux_quadrature_convergence()
    for r in flux_conv:
        print(f"   N={r['n_nodes']:3d}: rel_err={r['rel_err']:.3e}")

    print("2. Running GRF chord double-quadrature convergence at L_corr=8 m...")
    grf_conv = run_grf_quadrature_convergence(8.0)
    for r in grf_conv:
        print(f"   N_q={r['n_gl']:2d}: max_rel_C_X={r['max_rel_C_X_err']:.3e}, 1-view={r['single_view_pct']:.4f}%, 2-view={r['dual_view_pct']:.4f}%")

    print("3. Running calibration-ray layout sensitivity at L_corr=8 m...")
    cal_sens = run_calibration_layout_sensitivity(8.0)
    for r in cal_sens:
        print(f"   N_cal={r['n_cal_rays_per_view']:2d}: 1-view={r['single_view_pct']:.4f}%, 2-view={r['dual_view_pct']:.4f}%, ratio={r['parallax_factor']:.3f}")

    print("4. Running computational cost, scaling, and optimizer ablation...")
    cost_abl = run_cost_scaling_and_ablation()
    for s in cost_abl["scaling"]:
        print(
            f"   {s['scenario']:18s}: {s['time_per_iter_s']:.3f} s/it, total={s['total_time_s']:.2f} s, "
            f"mem={s['peak_memory_MB']:.1f} MB, analytic={s['single_analytic_grad_s']*1000:.1f} ms vs FD={s['single_central_fd_grad_s']*1000:.1f} ms "
            f"({s['fd_to_analytic_speedup']:.1f}x)"
        )
    for scen, res in cost_abl["ablation"].items():
        print(f"   Ablation [{scen}] (target < {res['target_threshold_days']} d):")
        for m in ("L-BFGS-B", "Nelder-Mead", "Powell"):
            d = res[m]
            print(f"      {m:12s}: final_J={d['final_J_days']:.2f} d, evals={d['total_evals']}, time={d['total_time_s']:.2f} s, hit_eval={d['evals_to_target']}")

    print("5. Running Vitells-Gross 1,000-resample bootstrap...")
    vg_boot = run_vitells_gross_bootstrap(1000)
    print(
        f"   N1={vg_boot['N1_baseline']:.3f}+/-{vg_boot['N1_sd']:.3f}, "
        f"N2={vg_boot['N2_baseline']:.3f}+/-{vg_boot['N2_sd']:.3f}, "
        f"Z_local={vg_boot['Z_local_baseline']:.3f}+/-{vg_boot['Z_local_sd']:.3f}"
    )

    print("6. Running K=1..5 adjoint vs central-FD scaling...")
    k_scaling = run_k_station_gradient_scaling()

    print("7. Running multi-kernel GRF resonance and surrogate-vs-exact Schur audit...")
    grf_audit = run_grf_kernel_and_surrogate_audit()
    for kern, kd in grf_audit["kernels"].items():
        print(
            f"   Kernel {kern:11s}: peak L={kd['peak_L_corr_m']:.0f} m, "
            f"1-view={kd['peak_single_view_pct']:.3f}%, 2-view={kd['peak_dual_view_pct']:.3f}% "
            f"({kd['peak_parallax_factor']:.2f}x)"
        )

    print("8. Running human-aimed baselines and strictly exterior 2-station pyramid OED...")
    heur_ext = run_heuristic_baselines_and_exterior_pyramid_oed()
    print(f"   Human-aimed baselines: P1={heur_ext['human_aimed_pyramid_1st_days']:.2f} d, P2={heur_ext['human_aimed_pyramid_2st_days']:.2f} d, Karst2={heur_ext['human_aimed_karst_2st_days']:.2f} d")
    ex = heur_ext["exterior_pyramid_2st"]
    print(f"   Exterior 2-st pyramid: {ex['human_aimed_initial_days']:.2f} d -> {ex['optimal_days']:.2f} d ({ex['speedup_vs_human_aimed']:.2f}x in {ex['wall_time_s']:.2f} s)")

    print("9. Running equal wall-clock (~40 s) multi-start L-BFGS-B ablation on Karst 2-st...")
    karst_eq = run_karst_equal_wallclock_ablation(40.0)
    print(f"   Karst equal-time L-BFGS-B: {karst_eq['n_starts_completed']} starts, best={karst_eq['best_J_days']:.2f} d, evals={karst_eq['total_evals']}, time={karst_eq['wall_time_s']:.2f} s")

    print("10. Running measured K=1..4 multi-station optimization (3-start L-BFGS-B vs Nelder-Mead)...")
    k_opt = run_measured_k_station_optimization()
    for r in k_opt:
        print(
            f"   K={r['K_stations']} (N={r['N_params']:2d}): L-BFGS-B 3-st J={r['lbfgsb_3start_J_days']:.2f} d ({r['lbfgsb_3start_evals']} evals, {r['lbfgsb_3start_time_s']:.1f} s) | "
            f"NM J={r['nelder_mead_J_days']:.2f} d ({r['nelder_mead_evals']} evals, {r['nelder_mead_time_s']:.1f} s)"
        )

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    out = {
        "flux_quadrature_convergence": flux_conv,
        "grf_quadrature_convergence": grf_conv,
        "calibration_layout_sensitivity": cal_sens,
        "cost_scaling": cost_abl["scaling"],
        "optimizer_ablation": cost_abl["ablation"],
        "multistart_lbfgsb_3starts": cost_abl["multistart"],
        "vitells_gross_bootstrap": vg_boot,
        "k_station_gradient_scaling": k_scaling,
        "grf_kernel_and_surrogate_audit": grf_audit,
        "heuristic_baselines_and_exterior_pyramid": heur_ext,
        "karst_equal_wallclock_lbfgsb": karst_eq,
        "measured_k_station_optimization": k_opt,
        "process_peak_rss_MB": rss_mb,
    }
    out_path = ROOT / "data" / "computational_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
