"""Statistical discovery theory: exact Poisson profile-likelihood ratios,
asymptotic systematic ceilings, the 2D spatial matched-filter GLRT,
and 2D Vitells-Gross Euler-characteristic look-elsewhere correction.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.stats import chi2, norm


def poisson_plr_stat(s: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    """Exact Poisson Asimov profile-likelihood discovery significance (Cowan et al., 2011).

    Z_A,stat = sqrt(2 * [(s + b) * ln(1 + s / b) - s]).
    """
    scalar = (np.ndim(s) == 0) and (np.ndim(b) == 0)
    s_arr = np.asarray(s, dtype=float)
    b_arr = np.maximum(np.asarray(b, dtype=float), 1.0e-12)
    ratio = np.maximum(s_arr / b_arr, -0.999999)
    q0 = 2.0 * ((s_arr + b_arr) * np.log1p(ratio) - s_arr)
    z = np.sign(s_arr) * np.sqrt(np.maximum(q0, 0.0))
    return float(z.reshape(())) if scalar else z


def poisson_plr_sys(
    s: np.ndarray | float, b: np.ndarray | float, sigma_b: np.ndarray | float
) -> np.ndarray | float:
    """Exact systematics-marginalized Poisson Asimov significance
    (Cousins, Linnemann, & Tucker, 2008; Cowan et al., 2011).
    """
    scalar = (np.ndim(s) == 0) and (np.ndim(b) == 0) and (np.ndim(sigma_b) == 0)
    s_arr = np.asarray(s, dtype=float)
    b_arr = np.maximum(np.asarray(b, dtype=float), 1.0e-12)
    sig = np.maximum(np.asarray(sigma_b, dtype=float), 0.0)

    eps_b = sig / b_arr
    # Smoothly fall back to stat-only PLR where background uncertainty is negligible
    use_stat = eps_b < 1.0e-6
    sig_safe = np.where(use_stat, 1.0e-6 * b_arr, sig)
    sig2 = sig_safe ** 2
    n_obs = s_arr + b_arr

    term1 = n_obs * np.log(
        np.maximum((n_obs * (b_arr + sig2)) / (b_arr ** 2 + n_obs * sig2), 1.0e-30)
    )
    term2 = (b_arr ** 2 / sig2) * np.log1p(
        np.maximum((sig2 * s_arr) / (b_arr * (b_arr + sig2)), -0.999999)
    )
    q0_sys = 2.0 * (term1 - term2)
    z_sys = np.sign(s_arr) * np.sqrt(np.maximum(q0_sys, 0.0))

    z_stat = poisson_plr_stat(s_arr, b_arr)
    res = np.where(use_stat, z_stat, z_sys)
    return float(res.reshape(())) if scalar else res


def asymptotic_systematic_ceiling(f_sb: np.ndarray | float, eps_b: np.ndarray | float) -> np.ndarray | float:
    """Closed-form infinite-exposure significance limit Z_max = lim_{T->inf} Z_A,sys(T).

    Z_max = sqrt(2 / eps_b^2 * [f - ln(1 + f)]), where f = s / b and eps_b = sigma_b / b.
    """
    scalar = (np.ndim(f_sb) == 0) and (np.ndim(eps_b) == 0)
    f = np.maximum(np.asarray(f_sb, dtype=float), 0.0)
    eb = np.maximum(np.asarray(eps_b, dtype=float), 1.0e-12)
    z_max = np.sqrt(np.maximum((2.0 / (eb ** 2)) * (f - np.log1p(f)), 0.0))
    return float(z_max.reshape(())) if scalar else z_max


def opacity_flux_elasticity(transport_model, opacity: float, cos_theta: float) -> float:
    """Compute dimensionless elasticity eta = |d ln Phi / d ln X|."""
    return float(transport_model.elasticity(opacity, cos_theta))


def exposure_for_significance(
    rate_void_per_day: float,
    rate_rock_per_day: float,
    eps_b: float = 0.0,
    target_z: float = 5.0,
    max_days: float = 1.0e5,
) -> float:
    """Solve for exposure time T (days) reaching discovery significance target_z.

    Returns np.inf if target_z exceeds the asymptotic systematic ceiling Z_max.
    """
    r_s = float(rate_void_per_day - rate_rock_per_day)
    r_b = float(rate_rock_per_day)
    if r_s <= 0.0 or r_b <= 0.0:
        return float("inf")
    if eps_b > 0.0:
        z_max = asymptotic_systematic_ceiling(r_s / r_b, eps_b)
        if target_z >= z_max - 1.0e-9:
            return float("inf")

    def _fn(log_t: float) -> float:
        t = float(np.exp(log_t))
        return float(poisson_plr_sys(r_s * t, r_b * t, eps_b * r_b * t) - target_z)

    # Bracket solution cleanly in log(T)
    lo, hi = np.log(1.0e-4), np.log(max_days)
    if _fn(hi) < 0.0:
        return float("inf")
    if _fn(lo) >= 0.0:
        return float(np.exp(lo))
    return float(np.exp(brentq(_fn, lo, hi, xtol=1.0e-9)))


def glrt_2d_significance(
    mu_void: np.ndarray,
    mu_rock: np.ndarray,
    cov_b: np.ndarray | None = None,
) -> float:
    """2D spatial matched-filter Poisson GLRT significance for the supplied bins.

    Without systematic background covariance (cov_b is None), evaluates the exact
    summed Poisson Asimov GLRT q0 = sum_i 2[(s_i+b_i)ln(1+s_i/b_i) - s_i].
    With correlated background covariance cov_b (N_pix x N_pix), forms the
    effective Poisson diagonal variance D_i = s_i^2 / q0_i and evaluates the
    exact Schur-equivalent correlated quadratic form s^T (D + cov_b)^(-1) s.
    """
    mv = np.asarray(mu_void, dtype=float).ravel()
    mr = np.maximum(np.asarray(mu_rock, dtype=float).ravel(), 1.0e-12)
    s = np.maximum(mv - mr, 0.0)

    q_pix = 2.0 * ((s + mr) * np.log1p(s / mr) - s)
    q_pix = np.maximum(q_pix, 0.0)
    if cov_b is None:
        return float(np.sqrt(np.sum(q_pix)))

    active = s > 1.0e-9
    if not np.any(active):
        return 0.0

    # For pixels with negligible signal (s_i -> 0), D_i -> b_i smoothly
    d_stat = np.where(s > 1.0e-6 * mr, (s ** 2) / np.maximum(q_pix, 1.0e-18), mr)
    A = np.diag(d_stat) + np.asarray(cov_b, dtype=float)
    sol = np.linalg.solve(A, s)
    q_sys = float(np.dot(s, sol))
    return float(np.sqrt(max(q_sys, 0.0)))


def euler_characteristic_2d(field_q0: np.ndarray, u: float) -> int:
    """Exact discrete 2D Euler characteristic phi(A_u) = V - E + F on a 2D grid.

    Follows Vitells and Gross (2011) excursion-set discretization: vertices V where
    q0 >= u, horizontal/vertical edges E where both endpoints >= u, and filled 2x2
    unit squares F where all 4 corners >= u.
    """
    exc = np.asarray(field_q0, dtype=float) >= float(u)
    V = int(np.sum(exc))
    E_horiz = int(np.sum(exc[:, :-1] & exc[:, 1:]))
    E_vert = int(np.sum(exc[:-1, :] & exc[1:, :]))
    F = int(np.sum(exc[:-1, :-1] & exc[:-1, 1:] & exc[1:, :-1] & exc[1:, 1:]))
    return V - (E_horiz + E_vert) + F


def calibrate_vitells_gross_2d(
    null_q0_maps: np.ndarray,
    u1: float = 0.5,
    u2: float = 2.0,
) -> dict[str, float]:
    """Calibrate the 2D Vitells-Gross (2011) global look-elsewhere constants (N1, N2)
    from an ensemble of one-sided null q0 = max(Z, 0)^2 test-statistic maps evaluated
    at low reference thresholds.

    Solves the 2x2 linear system:
        E[phi(A_u)] = Phi(-sqrt(u)) + exp(-u/2) * (N1 + sqrt(u) * N2)
    at u = u1 and u = u2.
    """
    maps = np.asarray(null_q0_maps, dtype=float)
    phi_1 = float(np.mean([euler_characteristic_2d(m, u1) for m in maps]))
    phi_2 = float(np.mean([euler_characteristic_2d(m, u2) for m in maps]))

    p_loc_1 = float(norm.sf(np.sqrt(u1)))
    p_loc_2 = float(norm.sf(np.sqrt(u2)))

    y1 = (phi_1 - p_loc_1) * np.exp(0.5 * u1)
    y2 = (phi_2 - p_loc_2) * np.exp(0.5 * u2)

    s1, s2 = np.sqrt(u1), np.sqrt(u2)
    N2 = (y2 - y1) / (s2 - s1)
    N1 = y1 - s1 * N2
    return {"N1": float(N1), "N2": float(N2), "phi_u1": phi_1, "phi_u2": phi_2, "u1": u1, "u2": u2}


def vitells_gross_p_global(
    z_local: np.ndarray | float,
    N1: float,
    N2: float,
    poisson_clumping: bool = False,
) -> np.ndarray | float:
    """Asymptotic 2D Vitells-Gross (2011) global p-value upper bound E[phi(A_u)]
    or Poisson-clumping probability 1 - exp(-E[phi(A_u)]).
    """
    z_arr = np.asarray(z_local, dtype=float)
    u = z_arr ** 2
    e_phi = norm.sf(z_arr) + np.exp(-0.5 * u) * (N1 + np.sqrt(np.maximum(u, 0.0)) * N2)
    if poisson_clumping:
        p_glob = -np.expm1(-np.maximum(e_phi, 0.0))
    else:
        p_glob = np.clip(e_phi, 0.0, 1.0)
    return float(p_glob.reshape(())) if np.ndim(z_local) == 0 else p_glob


def generate_correlated_null_fields(
    n_trials: int,
    grid_shape: tuple[int, int] = (41, 41),
    sigma_psf_pixels: float = 1.2,
    seed: int = 2026,
) -> np.ndarray:
    """Generate fast synthetic normalized 2D Gaussian matched-filter one-sided q0
    null fields with spatial correlation kernel sigma_psf_pixels.
    """
    rng = np.random.default_rng(seed)
    ny, nx = grid_shape
    # Pad edges so boundary variance remains exactly 1.0 after filtering
    pad = int(np.ceil(4.0 * max(sigma_psf_pixels, 1.0)))
    raw = rng.standard_normal((n_trials, ny + 2 * pad, nx + 2 * pad))
    if sigma_psf_pixels > 0.0:
        filt = np.empty((n_trials, ny, nx), dtype=float)
        # Compute analytical unit-variance filter normalization on a delta impulse
        imp = np.zeros((2 * pad + 1, 2 * pad + 1), dtype=float)
        imp[pad, pad] = 1.0
        ker = gaussian_filter(imp, sigma=sigma_psf_pixels, mode="constant")
        norm_factor = np.sqrt(np.sum(ker ** 2))
        for k in range(n_trials):
            sm = gaussian_filter(raw[k], sigma=sigma_psf_pixels, mode="constant")
            filt[k] = sm[pad : pad + ny, pad : pad + nx] / norm_factor
    else:
        filt = raw[:, pad : pad + ny, pad : pad + nx]

    z_pos = np.maximum(filt, 0.0)
    return z_pos ** 2
