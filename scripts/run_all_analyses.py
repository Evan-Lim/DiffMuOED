"""End-to-end deterministic computational pipeline for DiffMuOED.

Computes all physical, statistical, GRF covariance, OED optimization, empirical
field-benchmarking, and tropical karst results, saving both a canonical JSON
summary (data/computed_results.json) and PGFPlots-ready .dat tables
(manuscript/data/*.dat).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from diffmuoed import (
    DAY_SECONDS,
    RHO_AIR,
    RHO_LIMESTONE,
    DualViewGRFAnalysis,
    Hodoscope,
    PyramidTarget,
    TarantolaJointGravimetry,
    TransportModel,
    asymptotic_systematic_ceiling,
    calibrate_vitells_gross_2d,
    equatorial_flux_factor,
    evaluate_field_benchmarks,
    exposure_for_significance,
    glrt_2d_significance,
    grid_solid_angle_map,
    integrated_flux,
    make_batu_caves_proxy_target,
    mcs_rms_deflection,
    poisson_plr_stat,
    poisson_plr_sys,
    radiative_straggling_ratio,
    saturated_limestone_spec,
    small_angle_solid_angle,
    vitells_gross_p_global,
)
from diffmuoed.inference import generate_correlated_null_fields
from diffmuoed.oed import DiffMuOEDOptimizer, StationParam
from diffmuoed.transport import (
    CACO3_SPEC,
    LEGACY_SPEC,
    STANDARD_ROCK_SPEC,
    WATER_SPEC,
    total_stopping_power,
)


def _write_dat(path: Path, header: list[str], rows: list[list[float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(" ".join(header) + "\n")
        for row in rows:
            vals = []
            for v in row:
                if isinstance(v, str):
                    vals.append(v)
                else:
                    vals.append(f"{v:.6g}")
            f.write(" ".join(vals) + "\n")


def compute_realism_ladder(dat_dir: Path) -> dict:
    """Quantify the cumulative realism progression from naive legacy model to
    realistic tilted hodoscope and binning-invariant 2D matched-filter GLRT.
    """
    pyr = PyramidTarget()
    pyr0 = pyr.without_void()
    det = np.array([0.0, -40.0, 3.0])

    # Baseline 2-degree grid
    n_half = 20
    grid = np.arange(-n_half, n_half + 1, dtype=float) * 2.0
    AX, AY = np.meshgrid(np.radians(grid), np.radians(grid), indexing="xy")
    dx, dy, dz = np.tan(AX), np.tan(AY), np.ones_like(AX)
    norm_d = np.sqrt(dx ** 2 + dy ** 2 + 1.0)
    dirs = np.stack([dx / norm_d, dy / norm_d, dz / norm_d], axis=-1)
    ct = 1.0 / norm_d

    op_v = pyr.opacity(det, dirs, include_void=True)
    op_0 = pyr0.opacity(det, dirs, include_void=False)

    # Pixel (0, 30) index
    ix0 = int(np.argmin(np.abs(grid - 0.0)))
    iy30 = int(np.argmin(np.abs(grid - 30.0)))

    # Exact chamber-centre ray
    d_ctr = pyr.void_centre - det
    d_ctr = d_ctr / np.linalg.norm(d_ctr)
    ct_ctr = float(d_ctr[2])
    op_vc = float(pyr.opacity(det, d_ctr[None, :], include_void=True)[0])
    op_0c = float(pyr0.opacity(det, d_ctr[None, :], include_void=False)[0])

    tm_leg = TransportModel(spec=LEGACY_SPEC)
    tm_ca = TransportModel(spec=CACO3_SPEC)

    omega_sa = small_angle_solid_angle(2.0)
    omega_ex_map = grid_solid_angle_map(grid, grid, 2.0, exact=True)
    omega_ex_30 = float(omega_ex_map[iy30, ix0])

    # Step 1: Clean analytic geometry on (0, 30) pixel, small-angle Omega, constant CSDA, Gaussian Z
    f0_1 = float(tm_leg.transmitted_flux_exact(op_0[iy30, ix0], ct[iy30, ix0]))
    fv_1 = float(tm_leg.transmitted_flux_exact(op_v[iy30, ix0], ct[iy30, ix0]))
    r0_1 = f0_1 * 0.25 * omega_sa * DAY_SECONDS
    rv_1 = fv_1 * 0.25 * omega_sa * DAY_SECONDS
    s1_1d = (rv_1 - r0_1) / np.sqrt(r0_1)
    t5_step1 = (5.0 / s1_1d) ** 2
    t5_legacy = t5_step1
    t5_study_c_val = t5_step1

    # Step 2: Exact tangent-plane solid angle Omega_exact
    r0_2 = f0_1 * 0.25 * omega_ex_30 * DAY_SECONDS
    rv_2 = fv_1 * 0.25 * omega_ex_30 * DAY_SECONDS
    t5_step2 = (5.0 / ((rv_2 - r0_2) / np.sqrt(r0_2))) ** 2

    # Step 3: Groom CaCO3 stopping power
    f0_3 = float(tm_ca.transmitted_flux_exact(op_0[iy30, ix0], ct[iy30, ix0]))
    fv_3 = float(tm_ca.transmitted_flux_exact(op_v[iy30, ix0], ct[iy30, ix0]))
    r0_3 = f0_3 * 0.25 * omega_ex_30 * DAY_SECONDS
    rv_3 = fv_3 * 0.25 * omega_ex_30 * DAY_SECONDS
    t5_step3 = (5.0 / ((rv_3 - r0_3) / np.sqrt(r0_3))) ** 2

    # Step 4: Exact Poisson Asimov PLR (no Gaussian inflation)
    t5_step4 = exposure_for_significance(rv_3, r0_3, eps_b=0.0, target_z=5.0)

    # Step 5: Horizontal 0.5x0.5 m^2 two-plane hodoscope (H=0.50 m, eff=0.90, bg=15%)
    hodo_horiz = Hodoscope(area_m2=0.25, plane_sep_m=0.50, efficiency=0.90, background_frac=0.15, beta_x_rad=0.0, beta_y_rad=0.0)
    A_eff_h = hodo_horiz.effective_area_and_grads(dirs)["A_eff"]
    A_h_30 = float(A_eff_h[iy30, ix0])
    r0_5 = f0_3 * 1.15 * A_h_30 * omega_ex_30 * DAY_SECONDS
    rv_5 = (fv_3 + 0.15 * f0_3) * A_h_30 * omega_ex_30 * DAY_SECONDS
    t5_step5 = exposure_for_significance(rv_5, r0_5, eps_b=0.0, target_z=5.0)

    # Step 6: Tilted hodoscope aimed at chamber centre (beta_y = 30.84 deg)
    tilt_y = np.arctan2(40.0, 67.0)
    hodo_tilt = Hodoscope(area_m2=0.25, plane_sep_m=0.50, efficiency=0.90, background_frac=0.15, beta_x_rad=0.0, beta_y_rad=tilt_y)
    A_eff_t = hodo_tilt.effective_area_and_grads(dirs)["A_eff"]
    A_t_30 = float(A_eff_t[iy30, ix0])
    r0_6 = f0_3 * 1.15 * A_t_30 * omega_ex_30 * DAY_SECONDS
    rv_6 = (fv_3 + 0.15 * f0_3) * A_t_30 * omega_ex_30 * DAY_SECONDS
    t5_step6 = exposure_for_significance(rv_6, r0_6, eps_b=0.0, target_z=5.0)

    # Step 7: Binning-invariant 2D Spatial Matched-Filter GLRT (same tilted realistic hodoscope, stat-only vs 1% GRF sys)
    f0_map = tm_ca.transmitted_flux(op_0, ct)
    fv_map = tm_ca.transmitted_flux(op_v, ct)
    r0_map = f0_map * 1.15 * A_eff_t * omega_ex_map * DAY_SECONDS
    rv_map = (fv_map + 0.15 * f0_map) * A_eff_t * omega_ex_map * DAY_SECONDS

    z_glrt_30 = glrt_2d_significance(rv_map * 30.0, r0_map * 30.0)
    # Solve exact T for 5.0 sigma stat-only GLRT
    t5_step7 = float(brentq(lambda t: glrt_2d_significance(rv_map * t, r0_map * t) - 5.0, 0.05, 50.0))

    # Exterior detector comparison at y = -125 m (outside 115 m pyramid half-base)
    det_ext = np.array([0.0, -125.0, 3.0])
    op_v_ext = pyr.opacity(det_ext, dirs, include_void=True)
    op_0_ext = pyr0.opacity(det_ext, dirs, include_void=False)
    tilt_ext = np.arctan2(125.0, 67.0)  # ~61.8 deg zenith
    hodo_ext = Hodoscope(area_m2=0.25, plane_sep_m=0.50, efficiency=0.90, background_frac=0.15, beta_y_rad=tilt_ext)
    # Note: center ray is outside +-40 deg field unless camera itself is centered on void; tilt camera axis too!
    # For fair exterior comparison, evaluate camera aligned along the void line of sight:
    ax_ext = np.linspace(-30.0, 30.0, 31)
    AXe, AYe = np.meshgrid(np.radians(ax_ext), np.radians(ax_ext), indexing="xy")
    # Build camera basis centered at (0, 125, 67) normalized
    cam_fwd = np.array([0.0, 125.0, 67.0])
    cam_fwd /= np.linalg.norm(cam_fwd)
    cam_right = np.array([1.0, 0.0, 0.0])
    cam_up = np.cross(cam_fwd, cam_right)
    dirs_ext = (
        cam_fwd[None, None, :]
        + np.tan(AXe)[:, :, None] * cam_right[None, None, :]
        + np.tan(AYe)[:, :, None] * cam_up[None, None, :]
    )
    dirs_ext /= np.linalg.norm(dirs_ext, axis=-1, keepdims=True)
    ct_ext = np.clip(dirs_ext[..., 2], 0.05, 1.0)
    omega_ext = grid_solid_angle_map(ax_ext, ax_ext, 2.0, exact=True)
    op_v_e = pyr.opacity(det_ext, dirs_ext, include_void=True)
    op_0_e = pyr0.opacity(det_ext, dirs_ext, include_void=False)
    f0_e = tm_ca.transmitted_flux(op_0_e, ct_ext)
    fv_e = tm_ca.transmitted_flux(op_v_e, ct_ext)
    # Effective area along camera normal (overlap=1 at camera center)
    hodo_cam = Hodoscope(area_m2=0.25, plane_sep_m=0.50, efficiency=0.90, background_frac=0.15, beta_y_rad=0.0)
    # Use camera-local angles AXe, AYe directly
    L_h = 0.50
    A_cam = 0.25 * 0.90 * (1.0 / np.sqrt(1.0 + np.tan(AXe) ** 2 + np.tan(AYe) ** 2)) * np.maximum(0.0, 1.0 - np.abs(np.tan(AXe))) * np.maximum(0.0, 1.0 - np.abs(np.tan(AYe)))
    r0_e = f0_e * 1.15 * A_cam * omega_ext * DAY_SECONDS
    rv_e = (fv_e + 0.15 * f0_e) * A_cam * omega_ext * DAY_SECONDS
    t5_ext_glrt = float(brentq(lambda t: glrt_2d_significance(rv_e * t, r0_e * t) - 5.0, 0.05, 200.0))
    iy_e, ix_e = np.unravel_index(int(np.argmax(rv_e - r0_e)), rv_e.shape)
    t5_ext_pix = exposure_for_significance(float(rv_e[iy_e, ix_e]), float(r0_e[iy_e, ix_e]), eps_b=0.0, target_z=5.0)

    steps = [
        ("IdealPoint", t5_step1),
        ("ExactOmega", t5_step2),
        ("GroomCaCO3", t5_step3),
        ("PoissonPLR", t5_step4),
        ("HorizHodo", t5_step5),
        ("TiltedHodo", t5_step6),
        ("GLRT2D", t5_step7),
    ]
    _write_dat(
        dat_dir / "realism_ladder.dat",
        ["idx", "label", "T5_days"],
        [[i + 1, lbl, val] for i, (lbl, val) in enumerate(steps)],
    )

    # Also record exact baseline opacity values for Table 1 audit
    op_0_exact_30 = float(op_0[iy30, ix0])
    op_v_exact_30 = float(op_v[iy30, ix0])
    op_vert_clean = float(pyr0.opacity(det, np.array([[0.0, 0.0, 1.0]]), include_void=False)[0])
    deficit_30 = op_0_exact_30 - op_v_exact_30

    return {
        "legacy_headline_days": t5_legacy,
        "legacy_study_c_y40_days": t5_study_c_val,
        "exact_vertical_opacity_g_cm2": op_vert_clean,
        "exact_30deg_solid_opacity_g_cm2": op_0_exact_30,
        "exact_30deg_void_opacity_g_cm2": op_v_exact_30,
        "exact_30deg_deficit_g_cm2": deficit_30,
        "deficit_frac_solid_pct": 100.0 * deficit_30 / op_0_exact_30,
        "deficit_frac_void_pct": 100.0 * deficit_30 / op_v_exact_30,
        "exact_quad_counts_30d_rock": r0_1 * 30.0,
        "exact_quad_counts_30d_void": rv_1 * 30.0,
        "exact_quad_ratio_30d": rv_1 / r0_1,
        "step1_fixed_quad_days": t5_step1,
        "step2_exact_omega_days": t5_step2,
        "step3_groom_caco3_days": t5_step3,
        "step4_poisson_plr_days": t5_step4,
        "step5_horiz_hodoscope_days": t5_step5,
        "step6_tilted_hodoscope_days": t5_step6,
        "step7_2d_glrt_tilted_days": t5_step7,
        "exterior_y125_single_pixel_days": t5_ext_pix,
        "exterior_y125_2d_glrt_days": t5_ext_glrt,
        "exterior_center_opacity_g_cm2": float(op_0_e[15, 15]),
        "hodoscope_horiz_Aeff_30deg": A_h_30,
        "hodoscope_tilt_Aeff_30deg": A_t_30,
        "exact_vertical_flux_gt1GeV": float(integrated_flux(1.0, 1.0)),
    }


def compute_transport_and_mcs(dat_dir: Path) -> dict:
    """Compute stopping-power bias, CSDA-vs-straggling boundary, and Highland MCS."""
    depths = np.array([40.0, 80.0, 100.0, 125.5, 200.0, 300.0, 400.0, 600.0, 800.0, 1000.0, 1200.0])
    tm_leg = TransportModel(spec=LEGACY_SPEC)
    tm_ca = TransportModel(spec=CACO3_SPEC)

    strag = radiative_straggling_ratio(depths, spec=CACO3_SPEC, cos_theta=1.0, n_muons=25000, seed=2026)

    rows_depth = []
    depth_records = []
    for i, d_m in enumerate(depths):
        X = d_m * 100.0 * CACO3_SPEC.bulk_density
        emin_leg = float(tm_leg.minimum_energy(X))
        emin_ca = float(tm_ca.minimum_energy(X))
        f_leg = float(tm_leg.transmitted_flux_exact(X, 1.0))
        f_ca = float(tm_ca.transmitted_flux_exact(X, 1.0))
        flux_shift_pct = (f_ca - f_leg) / f_leg * 100.0
        strag_shift_pct = float(strag["shift_pct"][i])
        rows_depth.append([d_m, X, emin_leg, emin_ca, flux_shift_pct, strag_shift_pct])
        depth_records.append({
            "depth_m": float(d_m),
            "opacity_g_cm2": float(X),
            "E_min_legacy_GeV": emin_leg,
            "E_min_caco3_GeV": emin_ca,
            "stopping_power_flux_shift_pct": float(flux_shift_pct),
            "straggling_shift_pct": strag_shift_pct,
        })

    _write_dat(
        dat_dir / "transport_depth.dat",
        ["depth_m", "opacity", "emin_leg", "emin_ca", "sp_shift_pct", "strag_shift_pct"],
        rows_depth,
    )

    exit_E = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 35.0, 50.0])
    mcs = mcs_rms_deflection(125.5, exit_E, spec=CACO3_SPEC)
    rows_mcs = []
    for i in range(len(exit_E)):
        rows_mcs.append([
            float(exit_E[i]),
            float(mcs["theta0_mrad"][i]),
            float(mcs["theta0_deg"][i]),
            float(mcs["theta_space_deg"][i]),
        ])
    _write_dat(
        dat_dir / "mcs_deflection.dat",
        ["E_exit_GeV", "theta0_mrad", "theta0_deg", "theta_space_deg"],
        rows_mcs,
    )

    # Single-ray composition discrimination test at X = 26,440 g/cm^2 (125.5 m rock minus 20 m void)
    X_void = 26440.0
    tm_std = TransportModel(spec=STANDARD_ROCK_SPEC)
    tm_wat = TransportModel(spec=WATER_SPEC)
    e_ca = float(tm_ca.minimum_energy(X_void))
    e_wat = float(tm_wat.minimum_energy(X_void))
    f_ca_v = float(tm_ca.transmitted_flux_exact(X_void, np.cos(np.radians(30.0))))
    f_wat_v = float(tm_wat.transmitted_flux_exact(X_void, np.cos(np.radians(30.0))))

    return {
        "depth_regime": depth_records,
        "mcs_125m": {
            "exit_E_GeV": exit_E.tolist(),
            "theta0_mrad": mcs["theta0_mrad"].tolist(),
            "theta0_deg": mcs["theta0_deg"].tolist(),
            "theta_space_deg": mcs["theta_space_deg"].tolist(),
        },
        "composition_check_26440": {
            "caco3_Z_A": CACO3_SPEC.z_over_a,
            "caco3_Z2_A": CACO3_SPEC.z2_over_a,
            "water_Z_A": WATER_SPEC.z_over_a,
            "water_Z2_A": WATER_SPEC.z2_over_a,
            "Emin_caco3_GeV": e_ca,
            "Emin_water_GeV": e_wat,
            "flux_water_vs_caco3_pct": (f_wat_v - f_ca_v) / f_ca_v * 100.0,
        },
    }


def compute_systematics_and_glrt(dat_dir: Path) -> dict:
    """Compute asymptotic systematic ceilings and binning-invariant 2D GLRT."""
    pyr = PyramidTarget()
    pyr0 = pyr.without_void()
    det = np.array([0.0, -40.0, 3.0])

    # Baseline exact (0, 30) direction with Groom CaCO3 and exact solid angle (0.25 m^2)
    tm_ca = TransportModel(spec=CACO3_SPEC)
    d_30 = np.array([0.0, np.tan(np.radians(30.0)), 1.0])
    d_30 /= np.linalg.norm(d_30)
    op_v30 = float(pyr.opacity(det, d_30[None, :], include_void=True)[0])
    op_030 = float(pyr0.opacity(det, d_30[None, :], include_void=False)[0])
    ct_30 = float(d_30[2])
    eta_30 = float(tm_ca.elasticity(op_030, ct_30))

    from diffmuoed.detector import exact_pixel_solid_angle

    omega_30 = float(exact_pixel_solid_angle(0.0, np.radians(30.0), np.radians(2.0)))
    r_0 = float(tm_ca.transmitted_flux_exact(op_030, ct_30)) * 0.25 * omega_30 * DAY_SECONDS
    r_v = float(tm_ca.transmitted_flux_exact(op_v30, ct_30)) * 0.25 * omega_30 * DAY_SECONDS
    r_s = r_v - r_0
    f_sb = r_s / r_0

    T_grid = np.geomspace(1.0, 365.0, 65)
    deltas = [0.0, 0.01, 0.02, 0.04]
    ceilings = {}
    t5_sys = {}
    rows_sys = []
    for idx_t, T in enumerate(T_grid):
        row = [float(T)]
        for d_rho in deltas:
            eb = eta_30 * d_rho
            z_val = float(poisson_plr_sys(r_s * T, r_0 * T, eb * r_0 * T))
            row.append(z_val)
        rows_sys.append(row)

    for d_rho in deltas:
        eb = eta_30 * d_rho
        key = f"delta_{int(round(d_rho * 100))}pct"
        ceilings[key] = float("inf") if d_rho == 0.0 else float(asymptotic_systematic_ceiling(f_sb, eb))
        t5_sys[key] = exposure_for_significance(r_v, r_0, eps_b=eb, target_z=5.0)

    _write_dat(
        dat_dir / "sys_ceiling.dat",
        ["T_days", "Z_0pct", "Z_1pct", "Z_2pct", "Z_4pct"],
        rows_sys,
    )

    # Binning invariance across 0.5 to 5.0 deg (realistic tilted CaCO3 hodoscope + exact Omega)
    bins = [0.5, 1.0, 2.0, 4.0, 5.0]
    tilt_y = np.arctan2(40.0, 67.0)
    hodo_tilt = Hodoscope(area_m2=0.25, plane_sep_m=0.50, efficiency=0.90, background_frac=0.15, beta_y_rad=tilt_y)

    bin_records = []
    rows_bin = []
    for step_deg in bins:
        n_half = int(round(40.0 / step_deg))
        grid = np.arange(-n_half, n_half + 1, dtype=float) * step_deg
        AX, AY = np.meshgrid(np.radians(grid), np.radians(grid), indexing="xy")
        dx, dy, dz = np.tan(AX), np.tan(AY), np.ones_like(AX)
        norm_d = np.sqrt(dx ** 2 + dy ** 2 + 1.0)
        dirs = np.stack([dx / norm_d, dy / norm_d, dz / norm_d], axis=-1)
        ct = 1.0 / norm_d
        omega = grid_solid_angle_map(grid, grid, step_deg, exact=True)
        A_eff = hodo_tilt.effective_area_and_grads(dirs)["A_eff"]

        op_v = pyr.opacity(det, dirs, include_void=True)
        op_0 = pyr0.opacity(det, dirs, include_void=False)
        n_void_pix = int(np.sum((op_0 - op_v) > 50.0))

        f0 = tm_ca.transmitted_flux(op_0, ct)
        fv = tm_ca.transmitted_flux(op_v, ct)
        r0_m = f0 * 1.15 * A_eff * omega * DAY_SECONDS
        rv_m = (fv + 0.15 * f0) * A_eff * omega * DAY_SECONDS

        iy, ix = np.unravel_index(int(np.argmax(rv_m - r0_m)), rv_m.shape)
        z_pix_30 = float(poisson_plr_stat((rv_m[iy, ix] - r0_m[iy, ix]) * 30.0, r0_m[iy, ix] * 30.0))
        t5_pix = exposure_for_significance(float(rv_m[iy, ix]), float(r0_m[iy, ix]), eps_b=0.0, target_z=5.0)

        z_glrt_30 = glrt_2d_significance(rv_m * 30.0, r0_m * 30.0)
        t5_glrt = float(brentq(lambda t: glrt_2d_significance(rv_m * t, r0_m * t) - 5.0, 0.05, 50.0))
        speedup = t5_pix / t5_glrt

        rows_bin.append([step_deg, n_void_pix, z_pix_30, t5_pix, z_glrt_30, t5_glrt, speedup])
        bin_records.append({
            "step_deg": step_deg,
            "void_pixels": n_void_pix,
            "single_pixel_Z30": z_pix_30,
            "single_pixel_T5_days": t5_pix,
            "glrt_Z30": z_glrt_30,
            "glrt_T5_days": t5_glrt,
            "speedup": speedup,
        })

    _write_dat(
        dat_dir / "binning_glrt.dat",
        ["step_deg", "void_pix", "Z30_pix", "T5_pix", "Z30_glrt", "T5_glrt", "speedup"],
        rows_bin,
    )

    return {
        "elasticity_30deg": eta_30,
        "signal_to_background_30deg": f_sb,
        "ceilings_sigma": ceilings,
        "T5_sys_days": t5_sys,
        "binning_study": bin_records,
    }


def compute_grf_and_vitells_gross(dat_dir: Path) -> dict:
    """Compute 3D GRF correlation resonance, dual-view parallax, Tarantola joint
    gravimetry, and 2D Vitells-Gross global trials-factor calibration.
    """
    pyr = PyramidTarget()
    L_list = np.array([2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 22.0, 30.0, 45.0, 70.0, 100.0, 150.0, 200.0])

    dual = DualViewGRFAnalysis(pyr, sigma_rho=0.10)
    res_grf = dual.evaluate_resonance_curve(L_list)

    joint = TarantolaJointGravimetry(pyr, sigma_rho=0.10, grav_noise_uGal=12.0, muon_rel_opacity_err=0.005)
    res_joint = joint.evaluate_joint_curve(L_list)

    rows_grf = []
    for i in range(len(L_list)):
        rows_grf.append([
            float(L_list[i]),
            float(res_grf["uncalibrated_pct"][i]),
            float(res_grf["single_view_pct"][i]),
            float(res_joint["muon_only_pct"][i]),
            float(res_joint["joint_gravimetry_pct"][i]),
            float(res_grf["parallax_cross_corr"][i]),
        ])

    _write_dat(
        dat_dir / "grf_resonance.dat",
        ["L_corr", "uncal_pct", "view1_pct", "view2_pct", "joint_grav_pct", "cross_corr"],
        rows_grf,
    )

    # 2D Vitells-Gross look-elsewhere calibration and MC validation (sigma_psf = 2.0 px)
    null_cal = generate_correlated_null_fields(n_trials=400, grid_shape=(41, 41), sigma_psf_pixels=2.0, seed=2026)
    vg = calibrate_vitells_gross_2d(null_cal, u1=0.5, u2=2.0)

    # Empirical validation against 20,000 independent correlated null maps
    null_emp = generate_correlated_null_fields(n_trials=20000, grid_shape=(41, 41), sigma_psf_pixels=2.0, seed=777)
    max_q0 = np.max(null_emp, axis=(1, 2))

    z_scan = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5])
    rows_vg = []
    n_pix_indep = 1681
    for z in z_scan:
        u = z ** 2
        p_emp = float(np.mean(max_q0 >= u))
        p_vg_bound = float(vitells_gross_p_global(z, vg["N1"], vg["N2"], poisson_clumping=False))
        p_vg_clump = float(vitells_gross_p_global(z, vg["N1"], vg["N2"], poisson_clumping=True))
        p_sidak = float(1.0 - (1.0 - norm.sf(z)) ** n_pix_indep)
        # Write nan or small placeholder where empirical count is 0 so log-plot ignores cleanly
        emp_str = f"{p_emp:.6g}" if p_emp > 0.0 else "nan"
        rows_vg.append([float(z), emp_str, p_vg_bound, p_vg_clump, p_sidak])

    _write_dat(
        dat_dir / "vitells_gross.dat",
        ["Z_local", "p_emp", "p_vg_bound", "p_vg_clump", "p_sidak"],
        rows_vg,
    )

    # Solve exact Z_local threshold for global 5-sigma discovery (p_global = 2.8665e-7)
    p_target_5sig = float(norm.sf(5.0))
    z_loc_5sig_vg = float(
        brentq(lambda z: vitells_gross_p_global(z, vg["N1"], vg["N2"]) - p_target_5sig, 4.5, 7.5)
    )
    z_loc_5sig_sidak = float(
        brentq(lambda z: (1.0 - (1.0 - norm.sf(z)) ** n_pix_indep) - p_target_5sig, 5.0, 7.5)
    )
    z_glob_at_5loc_vg = float(norm.isf(vitells_gross_p_global(5.0, vg["N1"], vg["N2"])))
    z_glob_at_5loc_sidak = float(norm.isf(1.0 - (1.0 - norm.sf(5.0)) ** n_pix_indep))

    idx_peak = int(np.argmax(res_grf["single_view_pct"]))
    return {
        "L_corr_list": L_list.tolist(),
        "single_view_peak_L_m": float(L_list[idx_peak]),
        "single_view_peak_pct": float(res_grf["single_view_pct"][idx_peak]),
        "dual_view_at_peak_pct": float(res_grf["dual_view_pct"][idx_peak]),
        "joint_grav_at_peak_pct": float(res_joint["joint_gravimetry_pct"][idx_peak]),
        "parallax_suppression_at_peak": float(res_grf["single_view_pct"][idx_peak] / res_grf["dual_view_pct"][idx_peak]),
        "joint_suppression_at_peak": float(res_grf["single_view_pct"][idx_peak] / res_joint["joint_gravimetry_pct"][idx_peak]),
        "view1_at_10m_pct": float(res_grf["single_view_pct"][np.argmin(np.abs(L_list - 10.0))]),
        "view2_at_10m_pct": float(res_grf["dual_view_pct"][np.argmin(np.abs(L_list - 10.0))]),
        "joint_at_10m_pct": float(res_joint["joint_gravimetry_pct"][np.argmin(np.abs(L_list - 10.0))]),
        "view1_at_150m_pct": float(res_grf["single_view_pct"][np.argmin(np.abs(L_list - 150.0))]),
        "vitells_gross": {
            "N1": vg["N1"],
            "N2": vg["N2"],
            "Z_local_for_5sig_global_VG": z_loc_5sig_vg,
            "Z_local_for_5sig_global_Sidak": z_loc_5sig_sidak,
            "Z_global_at_5loc_VG": z_glob_at_5loc_vg,
            "Z_global_at_5loc_Sidak": z_glob_at_5loc_sidak,
            "exposure_penalty_VG_vs_local5": (z_loc_5sig_vg / 5.0) ** 2,
        },
    }


def compute_oed_benchmarks(dat_dir: Path, z_global_thresh: float) -> dict:
    """Run DiffMuOED L-BFGS-B optimization on Pyramid (1-station & 2-station)
    and Batu Caves proxy tropical tower karst.
    """
    tm_ca = TransportModel(spec=CACO3_SPEC)

    # 1. Pyramid multi-station OED over unknown cavity search prior (5-point cloud)
    pyr = PyramidTarget(smooth_eps=0.35)
    pyr_prior = [
        (0.0, 0.0, 70.0, 10.0),
        (-12.0, -8.0, 62.0, 10.0),
        (12.0, 8.0, 78.0, 10.0),
        (-10.0, 10.0, 68.0, 10.0),
        (10.0, -10.0, 72.0, 10.0),
    ]
    opt_pyr = DiffMuOEDOptimizer(
        target=pyr,
        transport=tm_ca,
        prior_voids=pyr_prior,
        field_deg=40.0,
        step_deg=4.0,
        L_corr_m=10.0,
        sigma_rho_prior=0.04,
        global_z_threshold=z_global_thresh,
        lambda_cost=0.15,
        smooth_eps=0.35,
    )

    # Naive initial 1-station horizontal setup at (0, -55)
    init_1 = [StationParam(x_m=0.0, y_m=-55.0, z_m=3.0, beta_x_rad=0.0, beta_y_rad=0.0, plane_sep_m=0.60)]
    bounds_1 = [((-60.0, 60.0), (-70.0, -25.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00))]
    res_pyr_1 = opt_pyr.optimize(init_1, bounds_1, maxiter=40)

    # Naive initial 2-station horizontal setup at (15, -55) and (-55, 15)
    init_2 = [
        StationParam(x_m=15.0, y_m=-55.0, z_m=3.0, beta_x_rad=0.0, beta_y_rad=0.0, plane_sep_m=0.60),
        StationParam(x_m=-55.0, y_m=15.0, z_m=3.0, beta_x_rad=0.0, beta_y_rad=0.0, plane_sep_m=0.60),
    ]
    bounds_2 = [
        ((-60.0, 60.0), (-70.0, -25.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)),
        ((-70.0, -25.0), (-60.0, 60.0), (-0.75, 0.75), (-0.75, 0.75), (0.30, 1.00)),
    ]
    res_pyr_2 = opt_pyr.optimize(init_2, bounds_2, maxiter=45)

    # 2. Batu Caves proxy tropical tower-karst OED (exterior deployment outside steep cliff toe)
    karst = make_batu_caves_proxy_target(smooth_eps=0.35)
    karst_prior = [
        (0.0, -14.0, 56.0, 8.0),
        (-10.0, -8.0, 52.0, 8.0),
        (10.0, -20.0, 60.0, 8.0),
    ]
    opt_karst = DiffMuOEDOptimizer(
        target=karst,
        transport=tm_ca,
        prior_voids=karst_prior,
        field_deg=60.0,
        step_deg=5.0,
        L_corr_m=10.0,
        sigma_rho_prior=0.04,
        global_z_threshold=z_global_thresh,
        lambda_cost=0.15,
        smooth_eps=0.35,
    )
    # Exterior placement outside steep southern cliff toe (y in [-105, -72]) and west flank (x in [-115, -75])
    init_k2 = [
        StationParam(x_m=22.0, y_m=-102.0, z_m=3.0, beta_x_rad=0.0, beta_y_rad=np.radians(15.0), plane_sep_m=0.60),
        StationParam(x_m=-110.0, y_m=15.0, z_m=3.0, beta_x_rad=np.radians(15.0), beta_y_rad=0.0, plane_sep_m=0.60),
    ]
    bounds_k2 = [
        ((-55.0, 55.0), (-105.0, -72.0), (-0.85, 0.85), (0.0, 1.15), (0.30, 1.00)),
        ((-118.0, -78.0), (-50.0, 40.0), (0.0, 1.15), (-0.85, 0.85), (0.30, 1.00)),
    ]
    res_karst_2 = opt_karst.optimize(init_k2, bounds_k2, maxiter=35)

    # Export OED convergence table
    max_len = max(len(res_pyr_1.objective_history), len(res_pyr_2.objective_history), len(res_karst_2.objective_history))
    rows_conv = []
    for k in range(max_len):
        v1 = res_pyr_1.objective_history[min(k, len(res_pyr_1.objective_history) - 1)]
        v2 = res_pyr_2.objective_history[min(k, len(res_pyr_2.objective_history) - 1)]
        vk = res_karst_2.objective_history[min(k, len(res_karst_2.objective_history) - 1)]
        rows_conv.append([k, v1, v2, vk])

    _write_dat(
        dat_dir / "oed_convergence.dat",
        ["iter", "pyr_1st_days", "pyr_2st_days", "karst_2st_days"],
        rows_conv,
    )

    _write_dat(
        dat_dir / "oed_positions.dat",
        ["tag", "x_m", "y_m", "bx_deg", "by_deg", "H_m"],
        [
            ["pyr_init_1", init_2[0].x_m, init_2[0].y_m, 0.0, 0.0, init_2[0].plane_sep_m],
            ["pyr_init_2", init_2[1].x_m, init_2[1].y_m, 0.0, 0.0, init_2[1].plane_sep_m],
            ["pyr_opt_1", res_pyr_2.stations[0].x_m, res_pyr_2.stations[0].y_m, np.degrees(res_pyr_2.stations[0].beta_x_rad), np.degrees(res_pyr_2.stations[0].beta_y_rad), res_pyr_2.stations[0].plane_sep_m],
            ["pyr_opt_2", res_pyr_2.stations[1].x_m, res_pyr_2.stations[1].y_m, np.degrees(res_pyr_2.stations[1].beta_x_rad), np.degrees(res_pyr_2.stations[1].beta_y_rad), res_pyr_2.stations[1].plane_sep_m],
        ],
    )

    def _station_dict(st: StationParam) -> dict:
        return {
            "x_m": st.x_m,
            "y_m": st.y_m,
            "beta_x_deg": float(np.degrees(st.beta_x_rad)),
            "beta_y_deg": float(np.degrees(st.beta_y_rad)),
            "plane_sep_m": st.plane_sep_m,
        }

    return {
        "pyramid_1station": {
            "initial_days": res_pyr_1.initial_T5_global_days,
            "optimal_days": res_pyr_1.expected_T5_global_days,
            "speedup": res_pyr_1.initial_T5_global_days / res_pyr_1.expected_T5_global_days,
            "n_iter": res_pyr_1.n_iterations,
            "stations": [_station_dict(s) for s in res_pyr_1.stations],
        },
        "pyramid_2station": {
            "initial_days": res_pyr_2.initial_T5_global_days,
            "optimal_days": res_pyr_2.expected_T5_global_days,
            "speedup": res_pyr_2.initial_T5_global_days / res_pyr_2.expected_T5_global_days,
            "n_iter": res_pyr_2.n_iterations,
            "stations": [_station_dict(s) for s in res_pyr_2.stations],
        },
        "karst_2station": {
            "initial_days": res_karst_2.initial_T5_global_days,
            "optimal_days": res_karst_2.expected_T5_global_days,
            "speedup": res_karst_2.initial_T5_global_days / res_karst_2.expected_T5_global_days,
            "n_iter": res_karst_2.n_iterations,
            "stations": [_station_dict(s) for s in res_karst_2.stations],
        },
    }


def compute_malaysian_karst_systematics(dat_dir: Path) -> dict:
    """Quantify monsoon groundwater saturation masking, time-lapse differential
    monitoring, DEM vertical error sensitivity, and equatorial geomagnetic open-sky
    calibration bias on the Batu Caves proxy tropical tower-karst target.
    """
    # 1. Monsoon groundwater saturation masking across ~80 m karst overburden
    karst_dry = make_batu_caves_proxy_target(density=2.50, void_centre=(0.0, -14.0, 56.0), void_radius=8.0)
    # Optimal exterior southern cliff-toe station at (0, -82, 3) aimed toward void
    det_k = np.array([0.0, -82.0, 3.0])
    d_void = karst_dry.void_centre - det_k
    d_void /= np.linalg.norm(d_void)
    ct_k = float(d_void[2])
    op_solid_dry = float(karst_dry.without_void().opacity(det_k, d_void[None, :], include_void=False)[0])
    rock_chord_m = op_solid_dry / (100.0 * 2.50)

    tm_dry = TransportModel(spec=CACO3_SPEC, R_c=16.5)
    # Evaluate 2-degree single-pixel and matched-filter 30-day fake significance across porosity phi in [0, 0.15]
    # Note: for matrix density 2.65 g/cm^3, at phi = 0.0566 dry density is ~2.50 g/cm^3;
    # here isolate pure water-addition increment: dry state (S_w=0) has baseline rho_dry = (1-phi)*rho_grain,
    # monsoon state (S_w=1) adds delta_rho = phi * 1.00 g/cm^3!
    phis = np.array([0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15])
    from diffmuoed.detector import exact_pixel_solid_angle

    omega_k = float(exact_pixel_solid_angle(0.0, np.arccos(ct_k), np.radians(2.0)))
    A_k = 0.25 * 0.90  # tilted hodoscope aligned with void ray

    rows_karst = []
    monsoon_records = []
    for phi in phis:
        spec_dry_phi = saturated_limestone_spec(phi, saturation=0.0, matrix_density=2.65)
        spec_wet_phi = saturated_limestone_spec(phi, saturation=1.0, matrix_density=2.65)
        rho_shift_pct = (spec_wet_phi.bulk_density - spec_dry_phi.bulk_density) / spec_dry_phi.bulk_density * 100.0

        # Added opacity across rock_chord_m due to pore water
        delta_X = rock_chord_m * 100.0 * (spec_wet_phi.bulk_density - spec_dry_phi.bulk_density)
        # Equivalent air-cave diameter (m) masking the same opacity: delta_X / (100 * rho_dry)
        equiv_cave_m = delta_X / (100.0 * spec_dry_phi.bulk_density)

        # Flux suppression in 30 days on a single 2-deg pixel & 2D patch (tilted 0.25 m^2)
        tm_d = TransportModel(spec=spec_dry_phi, R_c=16.5)
        tm_w = TransportModel(spec=spec_wet_phi, R_c=16.5)
        X_dry = rock_chord_m * 100.0 * spec_dry_phi.bulk_density
        X_wet = rock_chord_m * 100.0 * spec_wet_phi.bulk_density
        mu_dry_30 = float(tm_d.transmitted_flux_exact(X_dry, ct_k)) * A_k * omega_k * 30.0 * DAY_SECONDS
        mu_wet_30 = float(tm_w.transmitted_flux_exact(X_wet, ct_k)) * A_k * omega_k * 30.0 * DAY_SECONDS
        z_single_30 = (mu_dry_30 - mu_wet_30) / np.sqrt(max(mu_dry_30, 1.0))

        # Over a 16 m cave angular patch (~15 pixels of 2 deg) -> time-lapse differential SNR
        z_patch_30 = float(poisson_plr_stat((mu_dry_30 - mu_wet_30) * 15.0, mu_wet_30 * 15.0))

        rows_karst.append([float(phi * 100.0), rho_shift_pct, delta_X, equiv_cave_m, z_single_30, z_patch_30])
        monsoon_records.append({
            "porosity_pct": float(phi * 100.0),
            "bulk_density_shift_pct": float(rho_shift_pct),
            "added_opacity_g_cm2": float(delta_X),
            "equiv_masked_cave_m": float(equiv_cave_m),
            "single_pixel_shift_30d_sigma": float(z_single_30),
            "timelapse_patch_30d_sigma": float(z_patch_30),
        })

    _write_dat(
        dat_dir / "karst_systematics.dat",
        ["phi_pct", "rho_shift_pct", "delta_X", "equiv_cave_m", "z_pix_30d", "z_patch_30d"],
        rows_karst,
    )

    # 2. DEM vertical accuracy propagation (Sibaruddin et al., 2026: 1.86 m GNSS to 6.42 m ICESat-2)
    dem_errors = [0.0, 1.0, 1.86, 2.45, 4.0, 5.81, 6.42, 8.0]
    dem_records = []
    # For a steep 60-deg flank ray exiting at angle theta_exit, vertical error dz shifts path length by ~dz / cos(theta) or ~dz * tan(slope)
    # Measure exact opacity perturbation using KarstMassifTarget!
    op_nominal = float(karst_dry.without_void().opacity(det_k, d_void[None, :], include_void=False)[0])
    for dz_m in dem_errors:
        karst_pert = make_batu_caves_proxy_target(density=2.50, vertical_perturbation_m=dz_m)
        op_pert = float(karst_pert.without_void().opacity(det_k, d_void[None, :], include_void=False)[0])
        rel_op_err_pct = abs(op_pert - op_nominal) / op_nominal * 100.0
        eta_k = float(tm_dry.elasticity(op_nominal, ct_k))
        flux_bias_pct = rel_op_err_pct * eta_k
        dem_records.append({
            "dem_rmse_m": dz_m,
            "opacity_error_pct": rel_op_err_pct,
            "flux_bias_pct": flux_bias_pct,
        })

    # 3. Equatorial geomagnetic cutoff rigidity R_c = 16.5 GV (Peninsular Malaysia / Singapore 15.5-17.2 GV)
    E_grid = np.array([0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0, 75.0, 150.0])
    rows_eq = []
    for E_val in E_grid:
        fac_155 = float(equatorial_flux_factor(E_val, R_c=15.5, R_ref=3.0))
        fac_165 = float(equatorial_flux_factor(E_val, R_c=16.5, R_ref=3.0))
        fac_172 = float(equatorial_flux_factor(E_val, R_c=17.2, R_ref=3.0))
        rows_eq.append([float(E_val), fac_155, fac_165, fac_172])

    _write_dat(
        dat_dir / "equatorial_cutoff.dat",
        ["E_GeV", "ratio_155", "ratio_165", "ratio_172"],
        rows_eq,
    )

    # Integrated open-sky flux (>0.5 GeV and >1.0 GeV) vs underground rock (>75 GeV, 125.5 m)
    open_mid_05 = float(integrated_flux(0.5, 1.0, R_c=None))
    open_eq_05 = float(integrated_flux(0.5, 1.0, R_c=16.5, R_ref=3.0))
    open_mid_10 = float(integrated_flux(1.0, 1.0, R_c=None))
    open_eq_10 = float(integrated_flux(1.0, 1.0, R_c=16.5, R_ref=3.0))

    rock_mid_75 = float(integrated_flux(75.0, ct_k, R_c=None))
    rock_eq_75 = float(integrated_flux(75.0, ct_k, R_c=16.5, R_ref=3.0))

    open_deficit_05 = (open_eq_05 - open_mid_05) / open_mid_05
    open_deficit_10 = (open_eq_10 - open_mid_10) / open_mid_10
    rock_deficit_75 = (rock_eq_75 - rock_mid_75) / rock_mid_75

    # Open-sky efficiency calibration error: eff_measured = eff_true * (open_eq / open_mid)
    # Divides underground transmission by wrong open-sky normalization -> apparent flux boost (-open_deficit)
    # Maps to apparent rock-density bias delta_rho / rho = |Delta_cal| / eta
    eta_karst = float(tm_dry.elasticity(op_solid_dry, ct_k))
    app_density_bias_05_pct = abs(open_deficit_05) / eta_karst * 100.0
    app_density_bias_10_pct = abs(open_deficit_10) / eta_karst * 100.0

    return {
        "karst_rock_chord_m": rock_chord_m,
        "karst_solid_opacity_g_cm2": op_solid_dry,
        "karst_elasticity": eta_karst,
        "monsoon_saturation": monsoon_records,
        "dem_error_propagation": dem_records,
        "equatorial_cutoff": {
            "open_sky_deficit_gt05GeV_pct": open_deficit_05 * 100.0,
            "open_sky_deficit_gt10GeV_pct": open_deficit_10 * 100.0,
            "deep_rock_deficit_gt75GeV_pct": rock_deficit_75 * 100.0,
            "apparent_density_bias_05GeV_pct": app_density_bias_05_pct,
            "apparent_density_bias_10GeV_pct": app_density_bias_10_pct,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    dat_dir = ROOT / "manuscript" / "data"
    out_json = ROOT / "data" / "computed_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    print("[1/6] Computing realism ladder and forensic audit...")
    realism = compute_realism_ladder(dat_dir)

    print("[2/6] Computing depth-dependent stopping power, straggling MC, and MCS...")
    transport_mcs = compute_transport_and_mcs(dat_dir)

    print("[3/6] Computing systematic ceilings and binning-invariant 2D GLRT...")
    sys_glrt = compute_systematics_and_glrt(dat_dir)

    print("[4/6] Computing 3D GRF resonance, Tarantola gravimetry, and Vitells-Gross LEE...")
    grf_vg = compute_grf_and_vitells_gross(dat_dir)

    print("[5/6] Running DiffMuOED L-BFGS-B optimization benchmarks...")
    z_glob_thresh = grf_vg["vitells_gross"]["Z_local_for_5sig_global_VG"]
    oed_res = compute_oed_benchmarks(dat_dir, z_glob_thresh)

    print("[6/6] Running Tier-4 field benchmarks and Malaysian tropical karst systematics...")
    field_bench = evaluate_field_benchmarks()
    karst_res = compute_malaysian_karst_systematics(dat_dir)

    elapsed = time.perf_counter() - t0
    results = {
        "runtime_seconds": round(elapsed, 2),
        "realism_ladder": realism,
        "transport_and_mcs": transport_mcs,
        "systematics_and_glrt": sys_glrt,
        "grf_and_vitells_gross": grf_vg,
        "oed_benchmarks": oed_res,
        "field_benchmarks": field_bench,
        "malaysian_karst": karst_res,
    }

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Completed full computational pipeline in {elapsed:.2f} s -> {out_json}")


if __name__ == "__main__":
    main()
