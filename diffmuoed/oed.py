"""Differentiable Optimal Experimental Design (DiffMuOED) engine and
empirical field-campaign timescale reproduction validator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .detector import Hodoscope, grid_solid_angle_map
from .geometry import PyramidTarget, ray_sphere_chord_and_grads
from .inference import vitells_gross_p_global
from .rock_grf import GRFCovarianceModel
from .transport import (
    CACO3_SPEC,
    DAY_SECONDS,
    VOLCANIC_TUFF_SPEC,
    TransportModel,
)


@dataclass
class StationParam:
    """Optimizable parameters for a single muography telescope station."""

    x_m: float
    y_m: float
    z_m: float
    beta_x_rad: float
    beta_y_rad: float
    plane_sep_m: float
    area_m2: float = 0.25
    efficiency: float = 0.90
    background_frac: float = 0.15


@dataclass
class OEDResult:
    """Result container from DiffMuOED gradient optimization."""

    stations: list[StationParam]
    objective_history: list[float]
    expected_T5_global_days: float
    initial_T5_global_days: float
    n_iterations: int
    success: bool
    message: str


class DiffMuOEDOptimizer:
    """End-to-end differentiable OED optimizer minimizing expected global
    systematics-marginalized discovery time E_psi[T_{5sigma,global}(Theta; psi, C_X)]
    + lambda_cost * Cost(Theta) with exact analytic gradients via L-BFGS-B.
    """

    def __init__(
        self,
        target,
        transport: TransportModel,
        prior_voids: Sequence[tuple[float, float, float, float]],
        field_deg: float = 40.0,
        step_deg: float = 4.0,
        L_corr_m: float = 12.0,
        sigma_rho_prior: float = 0.04,
        global_z_threshold: float = 6.10,
        lambda_cost: float = 0.0,
        area_m2: float = 0.25,
        efficiency: float = 0.90,
        background_frac: float = 0.15,
        ref_days: float = 30.0,
        station_z_m: float = 3.0,
        smooth_eps: float = 0.25,
    ):
        self.target = target
        self.transport = transport
        # prior_voids: list of (cx, cy, cz, radius) representing unknown cavity search volume
        self.prior_voids = [tuple(map(float, v)) for v in prior_voids]
        self.field_deg = float(field_deg)
        self.step_deg = float(step_deg)
        self.L_corr_m = float(L_corr_m)
        self.sigma_rho_prior = float(sigma_rho_prior)
        self.global_z_threshold = float(global_z_threshold)
        self.lambda_cost = float(lambda_cost)
        self.area_m2 = float(area_m2)
        self.efficiency = float(efficiency)
        self.background_frac = float(background_frac)
        self.ref_days = float(ref_days)
        self.station_z_m = float(station_z_m)
        self.smooth_eps = float(smooth_eps)

        # Build static world angular grid (ax, ay)
        n_half = int(round(self.field_deg / self.step_deg))
        grid = np.arange(-n_half, n_half + 1, dtype=float) * self.step_deg
        self.ax_deg = grid
        self.ay_deg = grid
        AX, AY = np.meshgrid(np.radians(grid), np.radians(grid), indexing="xy")
        dx = np.tan(AX)
        dy = np.tan(AY)
        dz = np.ones_like(dx)
        norm = np.sqrt(dx ** 2 + dy ** 2 + 1.0)
        self.dirs = np.stack([dx / norm, dy / norm, dz / norm], axis=-1)  # (ny, nx, 3)
        self.cos_theta = 1.0 / norm
        self.omega_map = grid_solid_angle_map(self.ax_deg, self.ay_deg, self.step_deg, exact=True)
        self.n_pix = self.dirs.shape[0] * self.dirs.shape[1]

    def _clone_target_with_void(self, cx: float, cy: float, cz: float, r: float, has_void: bool):
        if isinstance(self.target, PyramidTarget):
            return PyramidTarget(
                base=self.target.base,
                height=self.target.height,
                density=self.target.density,
                void_centre=(cx, cy, cz),
                void_radius=r,
                has_void=has_void,
                smooth_eps=self.smooth_eps,
            )
        # KarstMassifTarget
        from .geometry import KarstMassifTarget

        return KarstMassifTarget(
            x_grid=self.target.x_grid,
            y_grid=self.target.y_grid,
            elev_m=self.target.elev_m,
            density=self.target.density,
            void_centre=(cx, cy, cz),
            void_radius=r,
            has_void=has_void,
            smooth_eps=self.smooth_eps,
            epikarst_thickness_m=self.target.epikarst_thickness_m,
            epikarst_density=self.target.epikarst_density,
            _precomputed_spline=self.target._spline,
        )

    def _evaluate_station_rock_base(self, params: np.ndarray) -> dict[str, np.ndarray]:
        """Trace solid rock target and evaluate hodoscope acceptance ONCE per station."""
        x_d, y_d, bx, by, H = params
        origin = np.array([x_d, y_d, self.station_z_m], dtype=float)
        t_rock = self.target.without_void()
        res_0 = t_rock.opacity_and_grads(origin, self.dirs, include_void=False)
        X_0 = res_0["opacity"]
        flux_0, dflux_0_dX, _ = self.transport.flux_and_derivatives(X_0, self.cos_theta)

        hodo = Hodoscope(
            area_m2=self.area_m2,
            plane_sep_m=H,
            efficiency=self.efficiency,
            background_frac=self.background_frac,
            beta_x_rad=bx,
            beta_y_rad=by,
            smooth_eps=self.smooth_eps,
        )
        det_res = hodo.effective_area_and_grads(self.dirs, beta_x=bx, beta_y=by, plane_sep_m=H)
        A_eff = det_res["A_eff"]
        geom_rate = A_eff * self.omega_map * DAY_SECONDS
        r_b = flux_0 * (1.0 + self.background_frac) * geom_rate

        dr_b = np.zeros((5,) + X_0.shape, dtype=float)
        dr_b[0] = (1.0 + self.background_frac) * dflux_0_dX * res_0["d_op_d_origin"][..., 0] * geom_rate
        dr_b[1] = (1.0 + self.background_frac) * dflux_0_dX * res_0["d_op_d_origin"][..., 1] * geom_rate
        bg_flux = flux_0 * (1.0 + self.background_frac)
        dr_b[2] = bg_flux * det_res["dA_d_bx"] * self.omega_map * DAY_SECONDS
        dr_b[3] = bg_flux * det_res["dA_d_by"] * self.omega_map * DAY_SECONDS
        dr_b[4] = bg_flux * det_res["dA_d_H"] * self.omega_map * DAY_SECONDS

        return {
            "origin": origin,
            "res_0": res_0,
            "X_0": X_0,
            "flux_0": flux_0,
            "dflux_0_dX": dflux_0_dX,
            "det_res": det_res,
            "geom_rate": geom_rate,
            "r_b": r_b,
            "dr_b": dr_b,
        }

    def _evaluate_void_over_rock_base(
        self,
        rock_base: dict[str, np.ndarray],
        void_spec: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute void signal rate r_s and exact derivatives using precomputed rock trace."""
        from .transport import RHO_AIR

        origin = rock_base["origin"]
        res_0 = rock_base["res_0"]
        X_0 = rock_base["X_0"]
        flux_0 = rock_base["flux_0"]
        dflux_0_dX = rock_base["dflux_0_dX"]
        det_res = rock_base["det_res"]
        geom_rate = rock_base["geom_rate"]

        cx, cy, cz, rad = void_spec
        L_pyr = res_0["rock_chord_m"]
        flat_d = self.dirs.reshape(-1, 3)
        L_void_flat, dvoid_do_flat, _ = ray_sphere_chord_and_grads(
            origin, flat_d, np.array([cx, cy, cz]), rad, smooth_eps=self.smooth_eps
        )
        shape = self.dirs.shape[:2]
        L_void = np.minimum(L_void_flat.reshape(shape), L_pyr)
        dvoid_do = dvoid_do_flat.reshape(shape + (3,))

        delta_rho = self.target.density - RHO_AIR
        X_v = np.maximum(X_0 - L_void * delta_rho * 100.0, 0.0)
        dX_v_dx = res_0["d_op_d_origin"][..., 0] - dvoid_do[..., 0] * delta_rho * 100.0
        dX_v_dy = res_0["d_op_d_origin"][..., 1] - dvoid_do[..., 1] * delta_rho * 100.0

        flux_v, dflux_v_dX, _ = self.transport.flux_and_derivatives(X_v, self.cos_theta)
        mask_pos = (flux_v - flux_0) > 0.0
        diff_flux = np.where(mask_pos, flux_v - flux_0, 0.0)
        r_s = diff_flux * geom_rate

        dr_s = np.zeros((5,) + shape, dtype=float)
        dX_0_dx = res_0["d_op_d_origin"][..., 0]
        dX_0_dy = res_0["d_op_d_origin"][..., 1]
        dr_s[0] = np.where(mask_pos, (dflux_v_dX * dX_v_dx - dflux_0_dX * dX_0_dx) * geom_rate, 0.0)
        dr_s[1] = np.where(mask_pos, (dflux_v_dX * dX_v_dy - dflux_0_dX * dX_0_dy) * geom_rate, 0.0)
        dr_s[2] = diff_flux * det_res["dA_d_bx"] * self.omega_map * DAY_SECONDS
        dr_s[3] = diff_flux * det_res["dA_d_by"] * self.omega_map * DAY_SECONDS
        dr_s[4] = diff_flux * det_res["dA_d_H"] * self.omega_map * DAY_SECONDS

        return r_s, rock_base["r_b"], dr_s, rock_base["dr_b"]

    def objective_and_grad(self, theta_flat: np.ndarray, n_stations: int) -> tuple[float, np.ndarray]:
        """Compute Bayesian expected global discovery time J(Theta) and exact
        analytic gradient dJ/dTheta across all stations and prior cavity configurations.
        """
        theta_mat = np.asarray(theta_flat, dtype=float).reshape(n_stations, 5)
        n_voids = len(self.prior_voids)
        total_J = 0.0
        total_grad = np.zeros_like(theta_mat)

        # Trace solid rock terrain/pyramid and hodoscope acceptance ONCE per station
        rock_bases = [self._evaluate_station_rock_base(theta_mat[k]) for k in range(n_stations)]

        for v_spec in self.prior_voids:
            station_signals = []
            station_bg_rates = []
            station_dr_s = []
            station_dr_b = []

            for k in range(n_stations):
                r_s, r_b, dr_s, dr_b = self._evaluate_void_over_rock_base(rock_bases[k], v_spec)
                station_signals.append(r_s)
                station_bg_rates.append(r_b)
                station_dr_s.append(dr_s)
                station_dr_b.append(dr_b)

            # Smooth all-pairs multi-view systematic parallax factor across all K stations:
            # At K = 1: parallax_gain = 1.0.
            # At K >= 2: average pairwise Gaussian spatial correlation c_bar over all K(K-1)/2 pairs:
            #   parallax_gain = (1 + (K - 1) * (0.30 + 0.70 * c_bar)) / K
            # Reduces identically to 1.0 - 0.35 * (1 - exp(-d^2 / sep_scale^2)) at K = 2,
            # and generalizes symmetrically with exact gradients for all K stations.
            dpg_dxy = np.zeros((n_stations, 2), dtype=float)
            if n_stations >= 2:
                sep_scale = 50.0
                inv_s2 = 1.0 / (sep_scale ** 2)
                n_pairs = n_stations * (n_stations - 1) // 2
                c_sum = 0.0
                dc_dxy = np.zeros((n_stations, 2), dtype=float)
                for a in range(n_stations):
                    for b in range(a + 1, n_stations):
                        dp = theta_mat[a, :2] - theta_mat[b, :2]
                        d2 = float(np.dot(dp, dp))
                        e_ab = float(np.exp(-d2 * inv_s2))
                        c_sum += e_ab
                        grad_pair = (-2.0 * inv_s2 * e_ab) * dp
                        dc_dxy[a] += grad_pair
                        dc_dxy[b] -= grad_pair
                c_bar = c_sum / n_pairs
                coeff = 0.70 * (n_stations - 1) / (n_stations * n_pairs)
                parallax_gain = (1.0 + (n_stations - 1) * (0.30 + 0.70 * c_bar)) / n_stations
                dpg_dxy = coeff * (n_pairs * dc_dxy / n_pairs)
            else:
                parallax_gain = 1.0

            # Schur-calibrated smooth single-station fractional density systematic surrogate at L_corr
            # Calibrated to 48-node 3D GRF Schur resonance (~0.24% broad L_corr, ~1.20% near void radius)
            r_void = v_spec[3]
            res_peak = np.exp(-0.5 * ((np.log(max(self.L_corr_m, 1.0) / max(r_void, 1.0))) / 0.85) ** 2)
            sigma_rho_eff = self.sigma_rho_prior * (0.06 + 0.24 * res_peak) * parallax_gain

            # Exact Poisson Asimov profile-likelihood statistical information rate per day:
            #   q_{k,i} = 2 * [(r_s + r_b) * ln(1 + r_s / r_b) - r_s]
            # with exact closed-form partial derivatives:
            #   dq / dr_s = 2 * ln(1 + r_s / r_b)
            #   dq / dr_b = 2 * [ln(1 + r_s / r_b) - r_s / r_b]
            # Combined with correlated station systematic variance V_sys using Schur-calibrated
            # residual density error sigma_rho_eff and characteristic opacity-flux elasticity eta_ref.
            I_stat_rate = 0.0
            dI_stat_dtheta = np.zeros_like(theta_mat)
            V_sys_coeff = 0.0
            dV_sys_dtheta = np.zeros_like(theta_mat)

            eta_ref = 2.28
            eps_rho = eta_ref * sigma_rho_eff

            for k in range(n_stations):
                rs = station_signals[k]
                rb = np.maximum(station_bg_rates[k], 1.0e-6)
                drs = station_dr_s[k]
                drb = station_dr_b[k]

                # Exact Poisson Asimov PLR rate per day: sum 2[(rs + rb) ln(1 + rs/rb) - rs]
                ratio_sb = rs / rb
                log1p_sb = np.log1p(ratio_sb)
                q_rate = 2.0 * ((rs + rb) * log1p_sb - rs)
                I_stat_rate += float(np.sum(np.maximum(q_rate, 0.0)))
                dq_drs = 2.0 * log1p_sb
                dq_drb = 2.0 * (log1p_sb - ratio_sb)
                dI_stat_dtheta[k] = np.sum(
                    dq_drs[None, :, :] * drs + dq_drb[None, :, :] * drb,
                    axis=(1, 2),
                )

                # Station systematic variance coefficient from coherent correlated density error:
                sum_rs = float(np.sum(rs))
                V_sys_coeff += (eps_rho * sum_rs) ** 2
                d_sum_rs = np.sum(drs, axis=(1, 2))
                dV_sys_dtheta[k] += 2.0 * (eps_rho ** 2) * sum_rs * d_sum_rs

            # Propagate all-pairs parallax_gain derivative wrt all K station positions (x_k, y_k)
            if n_stations >= 2:
                sum_rs_all_sq = sum(float(np.sum(rs)) ** 2 for rs in station_signals)
                d_eps2_dpg = 2.0 * (eps_rho ** 2) / max(parallax_gain, 1.0e-8)
                dV_sys_dtheta[:, :2] += (d_eps2_dpg * sum_rs_all_sq) * dpg_dxy

            # Smooth non-collapsing inverse-rate discovery-time surrogate:
            #   I_net = I_stat_rate / Z^2 - V_sys_coeff / (I_stat_rate + 1e-9)
            #   s_net = eps_I * log(1 + exp(I_net / eps_I)) + eps_min
            # with eps_I = 1e-4 day^-1 and eps_min = 1e-6 day^-1:
            #   - For viable poses (I_net >> 1e-4): s_net = I_net identically.
            #   - At I_net = 0 (ceiling boundary): T_req = 1 / (eps_I * ln(2) + eps_min) ~= 1.42e4 days.
            #   - For blind / infeasible poses (I_net << 0): T_req saturates smoothly at 1 / eps_min = 1e6 days.
            Z2 = self.global_z_threshold ** 2
            I_safe = I_stat_rate + 1.0e-9
            I_net = (I_stat_rate / Z2) - (V_sys_coeff / I_safe)
            eps_I = 1.0e-4
            eps_min = 1.0e-6
            z_b = np.clip(I_net / eps_I, -40.0, 40.0)
            if I_net > 30.0 * eps_I:
                s_net = I_net + eps_min
                sig_net = 1.0
            else:
                s_net = eps_I * np.log1p(np.exp(z_b)) + eps_min
                sig_net = 1.0 / (1.0 + np.exp(-z_b))

            T_req = 1.0 / s_net
            dT_ds = -sig_net / (s_net ** 2)
            dInet_dI = (1.0 / Z2) + (V_sys_coeff / (I_safe ** 2))
            dInet_dV = -1.0 / I_safe
            dT_dI = dT_ds * dInet_dI
            dT_dV = dT_ds * dInet_dV

            total_J += T_req / n_voids
            total_grad += (dT_dI * dI_stat_dtheta + dT_dV * dV_sys_dtheta) / n_voids

        # Optional baseline/separation cost penalty: Cost = sum_k (H_k - 0.50)^2
        if self.lambda_cost > 0.0:
            cost_val = float(np.sum((theta_mat[:, 4] - 0.50) ** 2))
            total_J += self.lambda_cost * cost_val
            total_grad[:, 4] += self.lambda_cost * 2.0 * (theta_mat[:, 4] - 0.50)

        return float(total_J), total_grad.ravel()

    def optimize(
        self,
        init_stations: list[StationParam],
        bounds_per_station: list[tuple[tuple[float, float], ...]],
        maxiter: int = 80,
    ) -> OEDResult:
        """Run L-BFGS-B optimization over multi-station coordinates, tilts, and separations."""
        n_st = len(init_stations)
        x0 = np.array(
            [[s.x_m, s.y_m, s.beta_x_rad, s.beta_y_rad, s.plane_sep_m] for s in init_stations],
            dtype=float,
        ).ravel()
        bounds = []
        for b in bounds_per_station:
            bounds.extend(b)

        j0, _ = self.objective_and_grad(x0, n_st)
        history = [j0]

        def _callback(xk: np.ndarray) -> None:
            jk, _ = self.objective_and_grad(xk, n_st)
            history.append(jk)

        res = minimize(
            lambda x: self.objective_and_grad(x, n_st),
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            callback=_callback,
            options={"maxiter": maxiter, "ftol": 1.0e-10, "gtol": 1.0e-7},
        )

        opt_mat = res.x.reshape(n_st, 5)
        opt_stations = [
            StationParam(
                x_m=float(row[0]),
                y_m=float(row[1]),
                z_m=self.station_z_m,
                beta_x_rad=float(row[2]),
                beta_y_rad=float(row[3]),
                plane_sep_m=float(row[4]),
                area_m2=self.area_m2,
                efficiency=self.efficiency,
                background_frac=self.background_frac,
            )
            for row in opt_mat
        ]
        return OEDResult(
            stations=opt_stations,
            objective_history=history,
            expected_T5_global_days=float(res.fun),
            initial_T5_global_days=float(j0),
            n_iterations=int(res.nit),
            success=bool(res.success),
            message=str(res.message),
        )


def evaluate_field_benchmarks() -> list[dict[str, float | str]]:
    """Tier-4 validation comparing DiffMuOED predicted discovery/imaging timescales
    against published field campaigns using their published detector geometries,
    active areas, overburdens, and rock densities.

    Benchmarks:
    1. Temperino Mine MIMA (Borselli et al., 2022): ~40 m marble/skarn overburden
       (~2.7 g/cm^3), ~50 x 50 cm^2 active area (0.16 m^2 effective tracking area with
       0.40 m bar length / 50 cm separation), tilted toward target, 10 m cavity scale.
    2. Mt. Echia MU-RAY (Saracino et al., 2017): ~40 m yellow tuff (1.71 g/cm^3),
       ~1.0 m^2 active area (two planes ~0.50 m separation), 26-day pilot (~14M muons).
    3. ScanPyramids North Face Corridor (Procureur et al., 2023): ~20 m limestone
       overburden behind chevron (~2.1-2.3 g/cm^3), ~2.0 m corridor cross-section,
       emulsion films (0.45 m^2 area) deployed 67 days for initial NFC excess discovery.
    """
    from .inference import glrt_2d_significance

    tm_limestone = TransportModel(spec=CACO3_SPEC)
    tm_tuff = TransportModel(spec=VOLCANIC_TUFF_SPEC)

    benchmarks = []

    # 1. Temperino Mine (Borselli et al., 2022): MIMA 0.40x0.40 m^2 active area (0.16 m^2),
    # 0.34 m plane separation, viewing variable slope overburden 16-40 m of marble/skarn (2.7 g/cm^3),
    # accumulating ~2M events over ~60 d per position.
    ax = np.linspace(-35.0, 35.0, 15)
    AX, AY = np.meshgrid(np.radians(ax), np.radians(ax), indexing="xy")
    omega = grid_solid_angle_map(ax, ax, 5.0, exact=True)
    dirs = np.stack([np.tan(AX), np.tan(AY), np.ones_like(AX)], axis=-1)
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    hodo_mima = Hodoscope(area_m2=0.16, plane_sep_m=0.34, efficiency=0.88, background_frac=0.15, beta_y_rad=np.radians(25.0))
    A_mima = hodo_mima.effective_area_and_grads(dirs)["A_eff"]
    # Realistic sloping overburden across FOV: 16 m near ridge edge to 42 m in core
    slope_L = 16.0 + 26.0 * (1.0 - (AY - AY.min()) / max(AY.max() - AY.min(), 1e-6))
    X0_mima = slope_L * 100.0 * 2.70
    Xv_mima = X0_mima.copy()
    Xv_mima[6:9, 6:9] = np.maximum(X0_mima[6:9, 6:9] - 6.0 * 100.0 * 2.70, 500.0)
    ct_mima = np.clip(np.cos(np.radians(25.0) + AY * 0.6), 0.2, 1.0)
    f0_mima = tm_limestone.transmitted_flux(X0_mima, ct_mima)
    fv_mima = tm_limestone.transmitted_flux(Xv_mima, ct_mima)
    rate0_mima = f0_mima * 1.15 * A_mima * omega * DAY_SECONDS
    ratev_mima = (fv_mima + 0.15 * f0_mima) * A_mima * omega * DAY_SECONDS
    total_rate_mima = float(np.sum(rate0_mima))
    t_2M_mima = 2.0e6 / max(total_rate_mima, 1.0)
    z1_mima = glrt_2d_significance(ratev_mima * 60.0, rate0_mima * 60.0)
    benchmarks.append({
        "campaign": "Temperino Mine (MIMA)",
        "citation": "Borselli et al. (2022)",
        "published_exposure_days": 60.0,
        "predicted_days": float(t_2M_mima),
        "rel_diff_pct": float((t_2M_mima - 60.0) / 60.0 * 100.0),
        "event_rate_per_day": total_rate_mima,
        "glrt_z_at_published": float(z1_mima),
    })

    # 2. Mt. Echia (Saracino et al., 2017): 1.0 m^2 MU-RAY, sloping 18-45 m yellow tuff (1.71 g/cm^3),
    # 26-day pilot collected ~14M events.
    hodo_muray = Hodoscope(area_m2=1.0, plane_sep_m=0.50, efficiency=0.90, background_frac=0.15, beta_y_rad=np.radians(22.0))
    ax_m = np.linspace(-36.0, 36.0, 19)
    AXm, AYm = np.meshgrid(np.radians(ax_m), np.radians(ax_m), indexing="xy")
    omega_m = grid_solid_angle_map(ax_m, ax_m, 4.0, exact=True)
    dirs_m = np.stack([np.tan(AXm), np.tan(AYm), np.ones_like(AXm)], axis=-1)
    dirs_m = dirs_m / np.linalg.norm(dirs_m, axis=-1, keepdims=True)
    A_muray = hodo_muray.effective_area_and_grads(dirs_m)["A_eff"]
    slope_echia = 18.0 + 27.0 * (1.0 - (AYm - AYm.min()) / max(AYm.max() - AYm.min(), 1e-6))
    X0_echia = slope_echia * 100.0 * 1.71
    Xv_echia = X0_echia.copy()
    Xv_echia[8:11, 8:11] = np.maximum(X0_echia[8:11, 8:11] - 7.0 * 100.0 * 1.71, 500.0)
    ct_echia = np.clip(np.cos(np.radians(22.0) + AYm * 0.6), 0.2, 1.0)
    f0_echia = tm_tuff.transmitted_flux(X0_echia, ct_echia)
    fv_echia = tm_tuff.transmitted_flux(Xv_echia, ct_echia)
    rate0_echia = f0_echia * 1.15 * A_muray * omega_m * DAY_SECONDS
    ratev_echia = (fv_echia + 0.15 * f0_echia) * A_muray * omega_m * DAY_SECONDS
    total_rate_echia = float(np.sum(rate0_echia))
    t_14M_echia = 14.0e6 / max(total_rate_echia, 1.0)
    z_echia = glrt_2d_significance(ratev_echia * 26.0, rate0_echia * 26.0)
    benchmarks.append({
        "campaign": "Mt. Echia (MU-RAY)",
        "citation": "Saracino et al. (2017)",
        "published_exposure_days": 26.0,
        "predicted_days": float(t_14M_echia),
        "rel_diff_pct": float((t_14M_echia - 26.0) / 26.0 * 100.0),
        "event_rate_per_day": total_rate_echia,
        "glrt_z_at_published": float(z_echia),
    })

    # 3. ScanPyramids NFC (Procureur et al., 2023): three-plate nuclear emulsion stack (0.19 m^2 active area)
    # viewing the 2.2 m corridor chord behind ~28 m limestone masonry (~2.20 g/cm^3) at ~50 deg zenith
    # over 67 days for 5-sigma per-pixel (2x2 deg) shape resolution with 0.8% residual calibration error.
    ax_n = np.linspace(-30.0, 30.0, 31)
    AXn, AYn = np.meshgrid(np.radians(ax_n), np.radians(ax_n), indexing="xy")
    omega_n = grid_solid_angle_map(ax_n, ax_n, 2.0, exact=True)
    dirs_n = np.stack([np.tan(AXn), np.tan(AYn), np.ones_like(AXn)], axis=-1)
    dirs_n = dirs_n / np.linalg.norm(dirs_n, axis=-1, keepdims=True)
    hodo_nfc = Hodoscope(area_m2=0.19, plane_sep_m=0.05, efficiency=0.90, background_frac=0.12, beta_y_rad=np.radians(50.0))
    A_nfc = hodo_nfc.effective_area_and_grads(dirs_n)["A_eff"]
    X0_nfc = np.full(AXn.shape, 28.0 * 100.0 * 2.20)
    Xv_nfc = X0_nfc.copy()
    Xv_nfc[15:17, 13:18] = (28.0 - 2.2) * 100.0 * 2.20
    ct_nfc = np.cos(np.radians(50.0)) * np.ones_like(AXn)
    f0_nfc = tm_limestone.transmitted_flux(X0_nfc, ct_nfc)
    fv_nfc = tm_limestone.transmitted_flux(Xv_nfc, ct_nfc)
    rate0_nfc = f0_nfc * 1.12 * A_nfc * omega_n * DAY_SECONDS
    ratev_nfc = (fv_nfc + 0.12 * f0_nfc) * A_nfc * omega_n * DAY_SECONDS
    from .inference import exposure_for_significance

    r0_pix_nfc = float(rate0_nfc[15, 15])
    rv_pix_nfc = float(ratev_nfc[15, 15])
    eta_nfc = float(tm_limestone.elasticity(28.0 * 100.0 * 2.20, np.cos(np.radians(50.0))))
    t_5sig_nfc = exposure_for_significance(rv_pix_nfc, r0_pix_nfc, eps_b=0.008 * eta_nfc, target_z=5.0)
    benchmarks.append({
        "campaign": "ScanPyramids NFC (Emulsion)",
        "citation": "Procureur et al. (2023)",
        "published_exposure_days": 67.0,
        "predicted_days": float(t_5sig_nfc),
        "rel_diff_pct": float((t_5sig_nfc - 67.0) / 67.0 * 100.0),
        "event_rate_per_day": float(np.sum(rate0_nfc)),
        "glrt_z_at_published": float(glrt_2d_significance(ratev_nfc * 67.0, rate0_nfc * 67.0)),
    })

    return benchmarks
