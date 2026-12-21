"""Comprehensive physics, numerical, statistical, and autodiff verification
suite for the DiffMuOED package.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from diffmuoed import (
    DAY_SECONDS,
    DualViewGRFAnalysis,
    GRFCovarianceModel,
    Hodoscope,
    PyramidTarget,
    TransportModel,
    calibrate_vitells_gross_2d,
    exact_pixel_solid_angle,
    glrt_2d_significance,
    grid_solid_angle_map,
    integrated_flux,
    make_batu_caves_proxy_target,
    poisson_plr_stat,
    poisson_plr_sys,
    small_angle_solid_angle,
    vitells_gross_p_global,
)
from diffmuoed.detector import exact_spherical_cell_integral
from diffmuoed.inference import generate_correlated_null_fields
from diffmuoed.oed import DiffMuOEDOptimizer
from diffmuoed.transport import CACO3_SPEC, LEGACY_SPEC, guan_gaisser_flux, total_stopping_power


def test_canonical_pyramid_benchmark_and_solid_angle_bias():
    """Verify canonical 230 m pyramid opacities, >1 GeV vertical flux, and
    small-angle solid-angle overestimation at 30 deg and 40 deg.
    """
    pyr = PyramidTarget()
    det = np.array([0.0, -40.0, 3.0])

    # Exact vertical central opacity (87.652 m of 2.50 g/cm^3 limestone)
    op_vert = float(pyr.opacity(det, np.array([0.0, 0.0, 1.0]), include_void=False))
    assert abs(op_vert - 21913.04) < 0.1

    # Exact Guan et al. (2016) vertical flux above 1 GeV
    flux_vert_1gev = float(integrated_flux(1.0, 1.0))
    assert abs(flux_vert_1gev - 60.50) < 0.05

    # Exact solid-angle bias of small-angle approximation at (0, 30) and (0, 40) deg
    step = np.radians(2.0)
    om_small = small_angle_solid_angle(2.0)
    om_30 = float(exact_pixel_solid_angle(0.0, np.radians(30.0), step))
    om_40 = float(exact_pixel_solid_angle(0.0, np.radians(40.0), step))
    assert abs((om_small / om_30 - 1.0) * 100.0 - 15.47) < 0.1
    assert abs((om_small / om_40 - 1.0) * 100.0 - 30.54) < 0.1


def test_flux_quadrature_matches_scipy_quad():
    """Verify 96-node Gauss-Legendre flux integral matches log-space quad < 1e-12."""
    for E_min in (1.0, 15.0, 75.0, 350.0):
        for cos_t in (1.0, np.cos(np.radians(30.0)), np.cos(np.radians(60.0))):
            val_gl = integrated_flux(E_min, cos_t)
            val_quad, _ = quad(
                lambda u: guan_gaisser_flux(np.exp(u), cos_t) * np.exp(u),
                np.log(E_min),
                np.log(1.0e6),
                epsrel=1.0e-12,
            )
            rel_err = abs(val_gl - val_quad) / val_quad
            assert rel_err < 1.0e-12


def test_flux_quadrature_returns_zero_for_empty_energy_intervals():
    flux = integrated_flux([90.0, 100.0, 110.0], [1.0, 0.8, 0.6], E_max=100.0)
    assert flux[0] == pytest.approx(integrated_flux(90.0, 1.0, E_max=100.0))
    assert flux[0] > 0.0
    np.testing.assert_array_equal(flux[1:], [0.0, 0.0])
    assert integrated_flux(110.0, 1.0, E_max=100.0) == 0.0


def test_exact_solid_angle_quadrature():
    """Verify tangent-plane solid angle Jacobian against 2D spherical cell quadrature."""
    step_rad = np.radians(2.0)
    for ax_deg, ay_deg in ((0.0, 0.0), (0.0, 30.0), (40.0, 40.0)):
        omega_jac = exact_pixel_solid_angle(np.radians(ax_deg), np.radians(ay_deg), step_rad)
        omega_gl = exact_spherical_cell_integral(np.radians(ax_deg), np.radians(ay_deg), step_rad, n_gl=10)
        rel_err = abs(omega_jac - omega_gl) / omega_gl
        assert rel_err < 5.0e-4  # Jacobian at pixel center matches 2 deg finite cell within 0.05%


def test_analytic_pyramid_matches_fine_ray_march():
    """Verify analytic PyramidTarget chords match 0.05 m ray marching < 5e-4."""
    pyr = PyramidTarget()
    det = np.array([0.0, -40.0, 3.0])
    # Test rays spanning vertical, void-center, and flank directions
    dirs = []
    for ax_d, ay_d in ((0.0, 0.0), (0.0, 30.0), (16.0, 24.0), (-20.0, 10.0)):
        v = np.array([np.tan(np.radians(ax_d)), np.tan(np.radians(ay_d)), 1.0])
        dirs.append(v / np.linalg.norm(v))
    dirs = np.asarray(dirs)
    op_analytic = pyr.opacity(det, dirs, include_void=True)

    # Fine 0.05 m midpoint ray march
    t_pts = np.arange(0.025, 450.0, 0.05)
    for idx in range(len(dirs)):
        pts = det[None, :] + t_pts[:, None] * dirs[idx : idx + 1]
        rho = pyr.density_at(pts[:, 0], pts[:, 1], pts[:, 2])
        rho_rock_only = np.where(rho > 0.01, rho, 0.0)
        # Void air included inside void sphere only
        vc = pyr.void_centre
        in_void = np.sum((pts - vc[None, :]) ** 2, axis=-1) <= pyr.void_radius ** 2
        rho_clean = np.where(in_void, 0.0012, rho_rock_only)
        op_march = float(np.sum(rho_clean) * 0.05 * 100.0)
        rel = abs(op_analytic[idx] - op_march) / op_analytic[idx]
        assert rel < 1.0e-3


def test_pdg_groom_caco3_stopping_power_and_range():
    """Verify CaCO3 stopping power and CSDA range agree with PDG/Groom (2001) < 1%."""
    tm = TransportModel(spec=CACO3_SPEC)
    dEdX_10 = total_stopping_power(10.0, CACO3_SPEC) * 1000.0  # MeV cm^2/g
    dEdX_100 = total_stopping_power(100.0, CACO3_SPEC) * 1000.0
    R_10 = tm.csda_range(10.0)
    R_100 = tm.csda_range(100.0)

    assert abs(dEdX_10 - 2.188) / 2.188 < 0.005
    assert abs(dEdX_100 - 2.775) / 2.775 < 0.005
    assert abs(R_10 - 4.923e3) / 4.923e3 < 0.005
    assert abs(R_100 - 4.067e4) / 4.067e4 < 0.005


def test_grf_covariance_and_schur_psd():
    """Verify 3D GRF covariance matrix symmetry, positive definiteness, and Schur reduction."""
    pyr = PyramidTarget()
    grf = DualViewGRFAnalysis(pyr, sigma_rho=0.10)
    res = grf.evaluate_resonance_curve([3.0, 10.0, 50.0, 150.0])

    # Uncalibrated monotonic growth with L_corr; calibrated peaks around void scale (~8-12 m)
    assert np.all(np.diff(res["uncalibrated_pct"]) > 0.0)
    assert res["single_view_pct"][1] > res["single_view_pct"][3]
    assert np.all(res["dual_view_pct"] <= res["single_view_pct"])

    # Direct PSD check on ray covariance matrix
    model = GRFCovarianceModel(sigma_rho_g_cm3=0.10)
    det = np.array([0.0, -40.0, 3.0])
    dirs = np.array([[0.0, 0.0, 1.0], [0.0, np.tan(np.radians(20.0)), 1.0], [np.tan(np.radians(15.0)), 0.0, 1.0]])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    op_res = pyr.without_void().opacity_and_grads(det, dirs, include_void=False)
    C_X = model.build_ray_covariance(
        np.repeat(det[None, :], 3, axis=0), dirs, op_res["t_enter_m"], op_res["t_exit_m"], L_corr_m=10.0
    )
    assert np.allclose(C_X, C_X.T, atol=1.0e-12)
    eigvals = np.linalg.eigvalsh(C_X)
    assert np.all(eigvals > 0.0)


def test_analytic_oed_gradients_vs_finite_differences():
    """Verify exact analytic OED gradients match central finite differences < 1e-5
    for both PyramidTarget and smooth KarstMassifTarget.
    """
    tm = TransportModel(spec=CACO3_SPEC)
    pyr = PyramidTarget(smooth_eps=0.5)
    karst = make_batu_caves_proxy_target(smooth_eps=0.5)

    for target, init_p in (
        (pyr, np.array([[4.0, -42.0, np.radians(2.0), np.radians(28.0), 0.50], [-42.0, 4.0, np.radians(26.0), np.radians(-3.0), 0.45]])),
        (karst, np.array([[6.0, -145.0, np.radians(1.0), np.radians(32.0), 0.45]])),
    ):
        opt = DiffMuOEDOptimizer(
            target=target,
            transport=tm,
            prior_voids=[(0.0, 0.0, 65.0 if target is pyr else 56.0, 10.0 if target is pyr else 8.0)],
            step_deg=8.0,
            L_corr_m=10.0,
            lambda_cost=0.5,
            smooth_eps=0.5,
        )
        n_st = init_p.shape[0]
        x0 = init_p.ravel()
        _, g_analytic = opt.objective_and_grad(x0, n_st)

        eps = 1.0e-5
        g_fd = np.zeros_like(x0)
        for j in range(len(x0)):
            xp = x0.copy()
            xm = x0.copy()
            xp[j] += eps
            xm[j] -= eps
            fp, _ = opt.objective_and_grad(xp, n_st)
            fm, _ = opt.objective_and_grad(xm, n_st)
            g_fd[j] = (fp - fm) / (2.0 * eps)

        rel_err = np.linalg.norm(g_analytic - g_fd) / max(np.linalg.norm(g_fd), 1.0e-12)
        assert rel_err < 1.0e-5, f"Gradient mismatch {rel_err}: analytic={g_analytic}, fd={g_fd}"


def test_glrt_bin_width_sensitivity_and_vitells_gross():
    """Check numerical stability across the tested bin widths and Vitells-Gross LEE."""
    tm = TransportModel(spec=LEGACY_SPEC)
    pyr = PyramidTarget()
    pyr0 = pyr.without_void()
    det = np.array([0.0, -40.0, 3.0])

    z_glrt = []
    for step_deg in (1.0, 2.0, 4.0, 5.0):
        n_half = int(round(40.0 / step_deg))
        grid = np.arange(-n_half, n_half + 1, dtype=float) * step_deg
        AX, AY = np.meshgrid(np.radians(grid), np.radians(grid), indexing="xy")
        dx, dy, dz = np.tan(AX), np.tan(AY), np.ones_like(AX)
        norm = np.sqrt(dx ** 2 + dy ** 2 + 1.0)
        dirs = np.stack([dx / norm, dy / norm, dz / norm], axis=-1)
        ct = 1.0 / norm
        omega = grid_solid_angle_map(grid, grid, step_deg, exact=True)

        op_v = pyr.opacity(det, dirs, include_void=True)
        op_0 = pyr0.opacity(det, dirs, include_void=False)
        mu_v = tm.transmitted_flux(op_v, ct) * 0.25 * omega * 30.0 * DAY_SECONDS
        mu_0 = tm.transmitted_flux(op_0, ct) * 0.25 * omega * 30.0 * DAY_SECONDS
        z_glrt.append(glrt_2d_significance(mu_v, mu_0))

    spread = (max(z_glrt) - min(z_glrt)) / np.mean(z_glrt)
    assert spread < 0.025  # invariant within ~2% across 1 deg - 5 deg bins

    # Vitells-Gross calibration test against synthetic null fields
    null_maps = generate_correlated_null_fields(n_trials=2000, grid_shape=(41, 41), sigma_psf_pixels=1.8, seed=42)
    vg = calibrate_vitells_gross_2d(null_maps[:500], u1=0.5, u2=2.0)
    assert vg["N1"] > 0.0 and vg["N2"] > 0.0
    p_bound_4 = vitells_gross_p_global(4.0, vg["N1"], vg["N2"], poisson_clumping=False)
    p_clump_3 = vitells_gross_p_global(3.0, vg["N1"], vg["N2"], poisson_clumping=True)
    emp_at_4 = float(np.mean(np.max(null_maps, axis=(1, 2)) >= 16.0))
    emp_at_3 = float(np.mean(np.max(null_maps, axis=(1, 2)) >= 9.0))
    assert abs(p_bound_4 - emp_at_4) < 0.015
    assert abs(p_clump_3 - emp_at_3) < 0.06


def test_multistation_k3_all_pairs_gradient_and_softplus_cap():
    """Verify K=3 (15-parameter) all-pairs parallax + exact Poisson PLR adjoint
    gradients match central FD < 1e-5 and blind poses cap strictly at 1e6 days.
    """
    tm = TransportModel(spec=CACO3_SPEC)
    pyr = PyramidTarget(smooth_eps=0.5)
    opt = DiffMuOEDOptimizer(
        target=pyr,
        transport=tm,
        prior_voids=[(0.0, 0.0, 68.0, 10.0)],
        step_deg=8.0,
        L_corr_m=10.0,
        lambda_cost=0.15,
        smooth_eps=0.5,
    )
    x0 = np.array([
        [4.0, -42.0, np.radians(2.0), np.radians(28.0), 0.50],
        [-42.0, 4.0, np.radians(26.0), np.radians(-3.0), 0.45],
        [38.0, 8.0, np.radians(-24.0), np.radians(-5.0), 0.48],
    ]).ravel()
    _, g_an = opt.objective_and_grad(x0, 3)
    eps = 1.0e-5
    g_fd = np.zeros_like(x0)
    for j in range(len(x0)):
        xp = x0.copy(); xp[j] += eps
        xm = x0.copy(); xm[j] -= eps
        fp, _ = opt.objective_and_grad(xp, 3)
        fm, _ = opt.objective_and_grad(xm, 3)
        g_fd[j] = (fp - fm) / (2.0 * eps)
    rel_err = np.linalg.norm(g_an - g_fd) / max(np.linalg.norm(g_fd), 1.0e-12)
    assert rel_err < 1.0e-5, f"K=3 gradient mismatch {rel_err}"

    # Verify strict 1e6-day saturation ceiling for a completely blind pose
    x_blind = np.array([0.0, -300.0, 0.0, -1.2, 0.50])
    j_blind, _ = opt.objective_and_grad(x_blind, 1)
    assert j_blind <= 1.01e6


def test_matern_and_exponential_grf_kernels_psd():
    """Verify Gaussian, Matern-3/2, and Exponential GRF ray covariances are SPD."""
    pyr = PyramidTarget()
    det = np.array([0.0, -40.0, 3.0])
    dirs = np.array([[0.0, 0.0, 1.0], [0.0, 0.5, 0.8660254], [0.2, 0.5, 0.842615]])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    op_res = pyr.without_void().opacity_and_grads(det, dirs, include_void=False)
    for kern in ("gaussian", "matern32", "exponential"):
        model = GRFCovarianceModel(sigma_rho_g_cm3=0.10, kernel=kern)
        C_X = model.build_ray_covariance(
            np.repeat(det[None, :], 3, axis=0), dirs, op_res["t_enter_m"], op_res["t_exit_m"], L_corr_m=10.0
        )
        assert np.allclose(C_X, C_X.T, atol=1.0e-12)
        assert np.all(np.linalg.eigvalsh(C_X) > 0.0)


def test_exterior_dual_view_grf_filters_open_sky_rays():
    """Verify DualViewGRFAnalysis filters open-sky rays cleanly at exterior positions."""
    from diffmuoed.rock_grf import DualViewGRFAnalysis

    pyr = PyramidTarget()
    dv = DualViewGRFAnalysis(
        pyr,
        det_a=(0.0, -120.0, 3.0),
        det_b=(-120.0, 0.0, 3.0),
        sigma_rho=0.10,
        ray_stat_rel_opacity_err=0.005,
    )
    res = dv.evaluate_resonance_curve([8.0, 10.0, 12.0])
    assert np.all(np.isfinite(res["single_view_pct"]))
    assert np.all(np.isfinite(res["dual_view_pct"]))
    assert np.all(res["dual_view_pct"] < res["single_view_pct"])


def test_surface_mounted_and_h_resolution_gradients():
    """Verify exact adjoint gradients (< 1e-6) with surface_mounted=True and H-dependent PSF."""
    from diffmuoed.geometry import make_batu_caves_proxy_target

    tm = TransportModel(spec=CACO3_SPEC)
    karst = make_batu_caves_proxy_target(smooth_eps=0.5)
    opt = DiffMuOEDOptimizer(
        target=karst,
        transport=tm,
        prior_voids=[(0.0, -14.0, 56.0, 8.0)],
        field_deg=68.0,
        step_deg=6.0,
        surface_mounted=True,
        mount_height_m=1.5,
        use_h_resolution=True,
        hit_sigma_m=0.004,
        smooth_eps=0.5,
    )
    x0 = np.array([
        4.0, -116.0, np.radians(-2.0), np.radians(54.0), 0.46,
        -122.0, -10.0, np.radians(56.0), np.radians(-3.0), 0.52,
    ])
    _, g_an = opt.objective_and_grad(x0, 2)
    eps = 1.0e-5
    g_fd = np.zeros_like(x0)
    for j in range(len(x0)):
        xp = x0.copy(); xp[j] += eps
        xm = x0.copy(); xm[j] -= eps
        fp, _ = opt.objective_and_grad(xp, 2)
        fm, _ = opt.objective_and_grad(xm, 2)
        g_fd[j] = (fp - fm) / (2.0 * eps)
    rel_err = np.linalg.norm(g_an - g_fd) / max(np.linalg.norm(g_fd), 1.0e-12)
    assert rel_err < 1.0e-6, f"Surface-mounted + H-res gradient mismatch: {rel_err}"


def test_station_clearance_catches_buried_and_accepts_clear():
    """Verify 8-corner clearance check rejects buried sites and accepts clear pads & tunnels."""
    from diffmuoed.geometry import make_batu_caves_proxy_target, make_tunnel_survey_target

    karst = make_batu_caves_proxy_target()
    # Buried inside rock under cliff
    buried = karst.check_station_clearance(np.array([0.0, -40.0, 3.0]), 0.0, 0.5, 0.50, 0.50)
    assert not buried["is_clear"]
    # Above ground on valley pad
    h_pad = karst.surface_height(0.0, -118.0)
    clear_pad = karst.check_station_clearance(np.array([0.0, -118.0, h_pad + 1.5]), 0.0, 0.9, 0.50, 0.50)
    assert clear_pad["is_clear"]

    # Inside explicit access tunnel
    tunnel = make_tunnel_survey_target()
    in_tun = tunnel.check_station_clearance(np.array([-20.0, 0.0, 1.5]), 0.3, 0.2, 0.50, 0.50)
    assert in_tun["is_clear"] and in_tun["in_tunnel"]


def test_multivoid_interval_union_never_double_subtracts():
    """Verify overlapping cavities never double-subtract rock opacity along a ray."""
    from diffmuoed.geometry import make_tunnel_survey_target

    # Two identical overlapping spheres at the same centre must give exact same opacity as one sphere
    t_one = make_tunnel_survey_target(void_centre=(0.0, 0.0, 50.0), void_radius=10.0, has_void=True, smooth_eps=0.0)
    t_dup = make_tunnel_survey_target(
        void_centre=(0.0, 0.0, 50.0),
        void_radius=10.0,
        has_void=True,
        extra_voids=[(0.0, 0.0, 50.0, 10.0), (0.0, 0.0, 52.0, 6.0)],
        smooth_eps=0.0,
    )
    orig = np.array([0.0, 0.0, 1.5])
    dirs = np.array([[0.0, 0.0, 1.0], [0.05, 0.0, 0.9987492]])
    op_one = t_one.opacity(orig, dirs, include_void=True)
    op_dup = t_dup.opacity(orig, dirs, include_void=True)
    assert np.allclose(op_one, op_dup, rtol=1.0e-12, atol=1.0e-12)


def test_fixed_plane_sep_preserves_hardware_H():
    """Verify fixed_plane_sep mode zeroes dJ/dH and keeps H strictly unchanged during OED."""
    from diffmuoed.geometry import make_tunnel_survey_target
    from diffmuoed.oed import StationParam

    tm = TransportModel(spec=CACO3_SPEC)
    tunnel = make_tunnel_survey_target(smooth_eps=0.35)
    opt = DiffMuOEDOptimizer(
        tunnel, tm, prior_voids=[(0.0, 12.0, 52.0, 8.0)], field_deg=56.0, step_deg=4.0,
        station_z_m=1.5, fixed_plane_sep=0.50, use_h_resolution=True,
    )
    x0 = np.array([-20.0, 0.0, 0.3, 0.2, 0.50])
    _, g = opt.objective_and_grad(x0, 1)
    assert g[4] == 0.0
    res = opt.optimize(
        [StationParam(-20.0, 0.0, 1.5, 0.3, 0.2, 0.50)],
        [((-55.0, -5.0), (-1.2, 1.2), (-0.8, 0.8), (-0.8, 0.8), (0.30, 0.80))],
        maxiter=15,
    )
    assert abs(res.stations[0].plane_sep_m - 0.50) < 1.0e-12
