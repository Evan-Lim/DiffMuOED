"""Differentiable Optimal Experimental Design (DiffMuOED) engine and
empirical field-campaign timescale plausibility benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .detector import (
    Hodoscope,
    adjoint_psf_blur_2d,
    differentiable_psf_blur_2d,
    grid_solid_angle_map,
    hit_angular_resolution_rad,
)
from .geometry import PyramidTarget, ray_sphere_chord_and_grads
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
    n_evaluations: int
    success: bool
    message: str


class DiffMuOEDOptimizer:
    """End-to-end differentiable OED optimizer minimizing expected global
    systematics-marginalized discovery time E_psi[T_{5sigma,global}(Theta; psi, C_X)]
    + lambda_cost * Cost(Theta) with exact single-pass adjoint gradients via L-BFGS-B.
    """

    def __init__(
        self,
        target,
        transport: TransportModel,
        prior_voids: Sequence[tuple[float, float, float, float]],
        prior_weights: Sequence[float] | None = None,
        field_deg: float = 40.0,
        step_deg: float = 4.0,
        L_corr_m: float = 10.0,
        sigma_rho_prior: float = 0.04,
        global_z_threshold: float = 6.24,
        lambda_cost: float = 0.0,
        area_m2: float = 0.25,
        efficiency: float = 0.90,
        background_frac: float = 0.15,
        ref_days: float = 30.0,
        station_z_m: float = 3.0,
        surface_mounted: bool = False,
        mount_height_m: float = 1.5,
        fixed_plane_sep: float | None = None,
        use_h_resolution: bool = True,
        hit_sigma_m: float = 0.002,
        mcs_sigma_rad: float = 0.008,
        use_two_plane_acceptance: bool = True,
        use_grf_systematics: bool = True,
        smooth_eps: float = 0.25,
    ):
        self.target = target
        self.transport = transport
        self.prior_voids = [tuple(map(float, v)) for v in prior_voids]
        if prior_weights is None:
            self.prior_weights = np.full(len(self.prior_voids), 1.0 / max(len(self.prior_voids), 1), dtype=float)
        else:
            w = np.asarray(prior_weights, dtype=float)
            if len(w) != len(self.prior_voids) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
                raise ValueError("prior_weights must be non-negative and match len(prior_voids)")
            self.prior_weights = w / float(np.sum(w))

        self.field_deg = float(field_deg)
        self.step_deg = float(step_deg)
        self.step_rad = float(np.radians(step_deg))
        self.L_corr_m = float(L_corr_m)
        self.sigma_rho_prior = float(sigma_rho_prior)
        self.global_z_threshold = float(global_z_threshold)
        self.lambda_cost = float(lambda_cost)
        self.area_m2 = float(area_m2)
        self.efficiency = float(efficiency)
        self.background_frac = float(background_frac)
        self.ref_days = float(ref_days)
        self.station_z_m = float(station_z_m)
        self.surface_mounted = bool(surface_mounted)
        self.mount_height_m = float(mount_height_m)
        self.fixed_plane_sep = None if fixed_plane_sep is None else float(fixed_plane_sep)
        self.use_h_resolution = bool(use_h_resolution)
        self.hit_sigma_m = float(hit_sigma_m)
        self.mcs_sigma_rad = float(mcs_sigma_rad)
        self.use_two_plane_acceptance = bool(use_two_plane_acceptance)
        self.use_grf_systematics = bool(use_grf_systematics)
        self.smooth_eps = float(smooth_eps)

        # Build static world tangent-plane angular grid (ax, ay)
        n_half = int(round(self.field_deg / self.step_deg))
        grid = np.arange(-n_half, n_half + 1, dtype=float) * self.step_deg
        self.ax_deg = grid
        self.ay_deg = grid
        AX, AY = np.meshgrid(np.radians(grid), np.radians(grid), indexing="xy")
        dx = np.tan(AX)
        dy = np.tan(AY)
        dz = np.ones_like(dx)
        norm = np.sqrt(dx ** 2 + dy ** 2 + 1.0)
        self.dirs = np.stack([dx / norm, dy / norm, dz / norm], axis=-1)
        self.cos_theta = 1.0 / norm
        self.omega_map = grid_solid_angle_map(self.ax_deg, self.ay_deg, self.step_deg, exact=True)
        self.n_pix = self.dirs.shape[0] * self.dirs.shape[1]

    def _station_origin_and_surface_grad(self, x_d: float, y_d: float) -> tuple[np.ndarray, float, float]:
        """Return station origin (x, y, z) and (dz/dx, dz/dy) for terrain-following mounts."""
        if self.surface_mounted:
            h_val, hx_val, hy_val = self.target.height_and_grad(np.array([x_d]), np.array([y_d]))
            z_d = float(np.asarray(h_val).ravel()[0]) + self.mount_height_m
            hx = float(np.asarray(hx_val).ravel()[0])
            hy = float(np.asarray(hy_val).ravel()[0])
            return np.array([x_d, y_d, z_d], dtype=float), hx, hy
        return np.array([x_d, y_d, self.station_z_m], dtype=float), 0.0, 0.0

    def _psf_sigma_pix_and_dH(self, H: float) -> tuple[float, float]:
        """Total angular PSF in pixels and exact derivative d(sigma_pix)/dH."""
        H_safe = max(float(H), 0.05)
        sig_hit = float(hit_angular_resolution_rad(1.0, H_safe, self.hit_sigma_m))
        sig_tot = float(np.sqrt(self.mcs_sigma_rad ** 2 + sig_hit ** 2))
        sigma_pix = sig_tot / self.step_rad
        # d(sig_tot)/dH = sig_hit * d(sig_hit)/dH / sig_tot = -2 * hit_sigma^2 / (sig_tot * H^3)
        dsigma_pix_dH = -(2.0 * (self.hit_sigma_m ** 2)) / (self.step_rad * sig_tot * (H_safe ** 3))
        return sigma_pix, dsigma_pix_dH

    def _evaluate_station_rock_base(self, params: np.ndarray) -> dict[str, np.ndarray]:
        """Trace solid rock target and evaluate hodoscope acceptance ONCE per station."""
        x_d, y_d, bx, by, H_raw = params
        H = self.fixed_plane_sep if self.fixed_plane_sep is not None else float(H_raw)
        origin, hx_d, hy_d = self._station_origin_and_surface_grad(float(x_d), float(y_d))

        t_rock = self.target.without_void()
        res_0 = t_rock.opacity_and_grads(origin, self.dirs, include_void=False)
        X_0 = res_0["opacity"]
        flux_0, dflux_0_dX, _ = self.transport.flux_and_derivatives(X_0, self.cos_theta)

        if self.use_two_plane_acceptance:
            hodo = Hodoscope(
                area_m2=self.area_m2,
                plane_sep_m=H,
                efficiency=self.efficiency,
                background_frac=self.background_frac,
                beta_x_rad=float(bx),
                beta_y_rad=float(by),
                smooth_eps=self.smooth_eps,
            )
            det_res = hodo.effective_area_and_grads(self.dirs, beta_x=float(bx), beta_y=float(by), plane_sep_m=H)
            A_eff = det_res["A_eff"]
            dA_dbx = det_res["dA_d_bx"]
            dA_dby = det_res["dA_d_by"]
            dA_dH = np.zeros_like(A_eff) if self.fixed_plane_sep is not None else det_res["dA_d_H"]
        else:
            # Idealized isotropic point counter (ingredient-ablation mode)
            A_eff = np.full_like(X_0, self.area_m2 * self.efficiency, dtype=float)
            dA_dbx = np.zeros_like(A_eff)
            dA_dby = np.zeros_like(A_eff)
            dA_dH = np.zeros_like(A_eff)

        geom_rate = A_eff * self.omega_map * DAY_SECONDS
        r_b = flux_0 * (1.0 + self.background_frac) * geom_rate

        dX_0_dx = res_0["d_op_d_origin"][..., 0] + res_0["d_op_d_origin"][..., 2] * hx_d
        dX_0_dy = res_0["d_op_d_origin"][..., 1] + res_0["d_op_d_origin"][..., 2] * hy_d

        dr_b = np.zeros((5,) + X_0.shape, dtype=float)
        dr_b[0] = (1.0 + self.background_frac) * dflux_0_dX * dX_0_dx * geom_rate
        dr_b[1] = (1.0 + self.background_frac) * dflux_0_dX * dX_0_dy * geom_rate
        bg_flux = flux_0 * (1.0 + self.background_frac)
        dr_b[2] = bg_flux * dA_dbx * self.omega_map * DAY_SECONDS
        dr_b[3] = bg_flux * dA_dby * self.omega_map * DAY_SECONDS
        dr_b[4] = bg_flux * dA_dH * self.omega_map * DAY_SECONDS

        return {
            "origin": origin,
            "hx_d": hx_d,
            "hy_d": hy_d,
            "H": H,
            "res_0": res_0,
            "X_0": X_0,
            "dX_0_dx": dX_0_dx,
            "dX_0_dy": dX_0_dy,
            "flux_0": flux_0,
            "dflux_0_dX": dflux_0_dX,
            "dA_dbx": dA_dbx,
            "dA_dby": dA_dby,
            "dA_dH": dA_dH,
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
        hx_d = rock_base["hx_d"]
        hy_d = rock_base["hy_d"]
        res_0 = rock_base["res_0"]
        X_0 = rock_base["X_0"]
        flux_0 = rock_base["flux_0"]
        dflux_0_dX = rock_base["dflux_0_dX"]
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
        dvoid_dx = dvoid_do[..., 0] + dvoid_do[..., 2] * hx_d
        dvoid_dy = dvoid_do[..., 1] + dvoid_do[..., 2] * hy_d
        dX_v_dx = rock_base["dX_0_dx"] - dvoid_dx * delta_rho * 100.0
        dX_v_dy = rock_base["dX_0_dy"] - dvoid_dy * delta_rho * 100.0

        flux_v, dflux_v_dX, _ = self.transport.flux_and_derivatives(X_v, self.cos_theta)
        mask_pos = (flux_v - flux_0) > 0.0
        diff_flux = np.where(mask_pos, flux_v - flux_0, 0.0)
        r_s = diff_flux * geom_rate

        dr_s = np.zeros((5,) + shape, dtype=float)
        dr_s[0] = np.where(mask_pos, (dflux_v_dX * dX_v_dx - dflux_0_dX * rock_base["dX_0_dx"]) * geom_rate, 0.0)
        dr_s[1] = np.where(mask_pos, (dflux_v_dX * dX_v_dy - dflux_0_dX * rock_base["dX_0_dy"]) * geom_rate, 0.0)
        dr_s[2] = diff_flux * rock_base["dA_dbx"] * self.omega_map * DAY_SECONDS
        dr_s[3] = diff_flux * rock_base["dA_dby"] * self.omega_map * DAY_SECONDS
        dr_s[4] = diff_flux * rock_base["dA_dH"] * self.omega_map * DAY_SECONDS

        return r_s, rock_base["r_b"], dr_s, rock_base["dr_b"]

    def expected_count_maps(
        self,
        stations: Sequence[StationParam],
        void_spec: tuple[float, float, float, float],
        live_days: float = 10.0,
    ) -> list[dict[str, np.ndarray]]:
        """Compute expected solid-rock, cavity, and excess track count maps per station."""
        out = []
        for st in stations:
            params = np.array([st.x_m, st.y_m, st.beta_x_rad, st.beta_y_rad, st.plane_sep_m], dtype=float)
            rb_info = self._evaluate_station_rock_base(params)
            rs_raw, rb_raw, _, _ = self._evaluate_void_over_rock_base(rb_info, void_spec)
            if self.use_h_resolution:
                sig_pix, _ = self._psf_sigma_pix_and_dH(rb_info["H"])
                rs_obs, _ = differentiable_psf_blur_2d(rs_raw, sig_pix)
                rb_obs, _ = differentiable_psf_blur_2d(rb_raw, sig_pix)
            else:
                rs_obs, rb_obs = rs_raw, rb_raw
            c_rock = rb_obs * float(live_days)
            c_excess = rs_obs * float(live_days)
            out.append(
                {
                    "ax_deg": self.ax_deg.copy(),
                    "ay_deg": self.ay_deg.copy(),
                    "origin": rb_info["origin"].copy(),
                    "counts_rock": c_rock,
                    "counts_void": c_rock + c_excess,
                    "counts_excess": c_excess,
                }
            )
        return out

    def objective_and_grad(self, theta_flat: np.ndarray, n_stations: int) -> tuple[float, np.ndarray]:
        """Compute Bayesian expected global discovery time J(Theta) and exact
        single-pass adjoint gradient dJ/dTheta across all stations and prior cavities.
        """
        theta_mat = np.asarray(theta_flat, dtype=float).reshape(n_stations, 5)
        total_J = 0.0
        total_grad = np.zeros_like(theta_mat)

        rock_bases = [self._evaluate_station_rock_base(theta_mat[k]) for k in range(n_stations)]

        for v_idx, v_spec in enumerate(self.prior_voids):
            w_v = float(self.prior_weights[v_idx])
            station_signals = []
            station_bg_rates = []
            station_dr_s = []
            station_dr_b = []
            station_psf_info = []

            for k in range(n_stations):
                r_s_raw, r_b_raw, dr_s_raw, dr_b_raw = self._evaluate_void_over_rock_base(rock_bases[k], v_spec)
                if self.use_h_resolution:
                    sig_pix, dsig_dH = self._psf_sigma_pix_and_dH(rock_bases[k]["H"])
                    r_s_obs, drs_dsig = differentiable_psf_blur_2d(r_s_raw, sig_pix)
                    r_b_obs, drb_dsig = differentiable_psf_blur_2d(r_b_raw, sig_pix)
                    station_psf_info.append((sig_pix, dsig_dH, drs_dsig, drb_dsig))
                else:
                    r_s_obs, r_b_obs = r_s_raw, r_b_raw
                    station_psf_info.append(None)

                station_signals.append(r_s_obs)
                station_bg_rates.append(r_b_obs)
                station_dr_s.append(dr_s_raw)
                station_dr_b.append(dr_b_raw)

            # Symmetric all-pairs multi-view systematic parallax factor across all K(K-1)/2 pairs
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
                dpg_dxy = coeff * dc_dxy
            else:
                parallax_gain = 1.0

            if self.use_grf_systematics:
                r_void = v_spec[3]
                res_peak = np.exp(-0.5 * ((np.log(max(self.L_corr_m, 1.0) / max(r_void, 1.0))) / 0.85) ** 2)
                sigma_rho_eff = self.sigma_rho_prior * (0.06 + 0.24 * res_peak) * parallax_gain
            else:
                sigma_rho_eff = 0.0

            I_stat_rate = 0.0
            dI_stat_dtheta = np.zeros_like(theta_mat)
            V_sys_coeff = 0.0
            dV_sys_dtheta = np.zeros_like(theta_mat)

            eta_ref = 2.28
            eps_rho = eta_ref * sigma_rho_eff

            for k in range(n_stations):
                rs = np.maximum(station_signals[k], 0.0)
                rb = np.maximum(station_bg_rates[k], 1.0e-6)
                drs_raw = station_dr_s[k]
                drb_raw = station_dr_b[k]

                ratio_sb = rs / rb
                log1p_sb = np.log1p(ratio_sb)
                q_rate = 2.0 * ((rs + rb) * log1p_sb - rs)
                I_stat_rate += float(np.sum(np.maximum(q_rate, 0.0)))
                dq_drs = 2.0 * log1p_sb
                dq_drb = 2.0 * (log1p_sb - ratio_sb)

                sum_rs = float(np.sum(rs))
                V_sys_coeff += (eps_rho * sum_rs) ** 2
                dV_drs_obs = np.full_like(rs, 2.0 * (eps_rho ** 2) * sum_rs)

                psf_inf = station_psf_info[k]
                if psf_inf is not None:
                    sig_pix, dsig_dH, drs_dsig, drb_dsig = psf_inf
                    adj_I_rs_raw = adjoint_psf_blur_2d(dq_drs, sig_pix)
                    adj_I_rb_raw = adjoint_psf_blur_2d(dq_drb, sig_pix)
                    adj_V_rs_raw = adjoint_psf_blur_2d(dV_drs_obs, sig_pix)

                    dI_stat_dtheta[k] = np.sum(
                        adj_I_rs_raw[None, :, :] * drs_raw + adj_I_rb_raw[None, :, :] * drb_raw,
                        axis=(1, 2),
                    )
                    dV_sys_dtheta[k] = np.sum(adj_V_rs_raw[None, :, :] * drs_raw, axis=(1, 2))
                    if self.fixed_plane_sep is None:
                        dI_stat_dtheta[k, 4] += float(
                            np.sum(dq_drs * drs_dsig + dq_drb * drb_dsig)
                        ) * dsig_dH
                        dV_sys_dtheta[k, 4] += float(np.sum(dV_drs_obs * drs_dsig)) * dsig_dH
                else:
                    dI_stat_dtheta[k] = np.sum(
                        dq_drs[None, :, :] * drs_raw + dq_drb[None, :, :] * drb_raw,
                        axis=(1, 2),
                    )
                    dV_sys_dtheta[k] = np.sum(dV_drs_obs[None, :, :] * drs_raw, axis=(1, 2))

            if n_stations >= 2 and self.use_grf_systematics:
                sum_rs_all_sq = sum(float(np.sum(np.maximum(rs, 0.0))) ** 2 for rs in station_signals)
                d_eps2_dpg = 2.0 * (eps_rho ** 2) / max(parallax_gain, 1.0e-8)
                dV_sys_dtheta[:, :2] += (d_eps2_dpg * sum_rs_all_sq) * dpg_dxy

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

            total_J += w_v * T_req
            total_grad += w_v * (dT_dI * dI_stat_dtheta + dT_dV * dV_sys_dtheta)

        if self.lambda_cost > 0.0 and self.fixed_plane_sep is None:
            cost_val = float(np.sum((theta_mat[:, 4] - 0.50) ** 2))
            total_J += self.lambda_cost * cost_val
            total_grad[:, 4] += self.lambda_cost * 2.0 * (theta_mat[:, 4] - 0.50)

        if self.fixed_plane_sep is not None:
            total_grad[:, 4] = 0.0

        return float(total_J), total_grad.ravel()

    def optimize(
        self,
        init_stations: list[StationParam],
        bounds_per_station: list[tuple[tuple[float, float], ...]],
        maxiter: int = 120,
    ) -> OEDResult:
        """Run bounded L-BFGS-B optimization over multi-station coordinates, tilts, and spacings."""
        n_st = len(init_stations)
        x0 = np.array(
            [
                [
                    s.x_m,
                    s.y_m,
                    s.beta_x_rad,
                    s.beta_y_rad,
                    self.fixed_plane_sep if self.fixed_plane_sep is not None else s.plane_sep_m,
                ]
                for s in init_stations
            ],
            dtype=float,
        ).ravel()
        bounds = []
        for b in bounds_per_station:
            b_list = list(b)
            if self.fixed_plane_sep is not None:
                b_list[4] = (self.fixed_plane_sep, self.fixed_plane_sep)
            bounds.extend(b_list)

        j0, _ = self.objective_and_grad(x0, n_st)
        history = [j0]
        eval_counter = [0]

        def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            eval_counter[0] += 1
            return self.objective_and_grad(x, n_st)

        def _callback(xk: np.ndarray) -> None:
            jk, _ = self.objective_and_grad(xk, n_st)
            history.append(jk)

        res = minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            callback=_callback,
            options={"maxiter": maxiter, "ftol": 1.0e-12, "gtol": 1.0e-8},
        )

        opt_mat = res.x.reshape(n_st, 5)
        opt_stations = []
        for row in opt_mat:
            orig, _, _ = self._station_origin_and_surface_grad(float(row[0]), float(row[1]))
            opt_stations.append(
                StationParam(
                    x_m=float(row[0]),
                    y_m=float(row[1]),
                    z_m=float(orig[2]),
                    beta_x_rad=float(row[2]),
                    beta_y_rad=float(row[3]),
                    plane_sep_m=float(self.fixed_plane_sep if self.fixed_plane_sep is not None else row[4]),
                    area_m2=self.area_m2,
                    efficiency=self.efficiency,
                    background_frac=self.background_frac,
                )
            )
        return OEDResult(
            stations=opt_stations,
            objective_history=history,
            expected_T5_global_days=float(res.fun),
            initial_T5_global_days=float(j0),
            n_iterations=int(res.nit),
            n_evaluations=int(eval_counter[0]),
            success=bool(res.success),
            message=str(res.message),
        )


def evaluate_field_benchmarks() -> list[dict[str, float | str]]:
    """Empirical physics-plausibility comparison against three published field campaigns
    using their published detector orientations (vertical zenith at Temperino Mine and
    Mt. Echia; 50 deg tilted emulsion at ScanPyramids NFC) and exact world-frame ray
    zenith angles cos(theta_zenith) = d_z for every ray.

    Note: The three published campaigns use distinct duration criteria (reconstructed
    track count at Temperino, raw acquired triggers at Mt. Echia, and 5-sigma initial
    discovery excess at ScanPyramids NFC), which are explicitly reported per entry.
    """
    from .inference import exposure_for_significance, glrt_2d_significance

    tm_limestone = TransportModel(spec=CACO3_SPEC)
    tm_tuff = TransportModel(spec=VOLCANIC_TUFF_SPEC)

    benchmarks = []

    # Shared exact 2-deg world tangent-plane grid spanning +-54 deg around vertical
    ax = np.linspace(-54.0, 54.0, 55)
    AX, AY = np.meshgrid(np.radians(ax), np.radians(ax), indexing="xy")
    omega = grid_solid_angle_map(ax, ax, 2.0, exact=True)
    dirs = np.stack([np.tan(AX), np.tan(AY), np.ones_like(AX)], axis=-1)
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    cos_zen = dirs[..., 2]  # Exact world-frame ray zenith cosine

    # 1. Temperino Mine (Borselli et al., 2022, Fig. 4): vertical MIMA (0.40x0.40 m^2 = 0.16 m^2,
    # H = 0.34 m, zenith-pointing beta = 0 deg) beneath sloping ~24-50 m marble/skarn hillside
    # (rho = 2.70 g/cm^3), accumulating ~2M reconstructed tracks over ~60 d per position.
    hodo_mima = Hodoscope(
        area_m2=0.16, plane_sep_m=0.34, efficiency=0.88, background_frac=0.15, beta_x_rad=0.0, beta_y_rad=0.0
    )
    A_mima = hodo_mima.effective_area_and_grads(dirs)["A_eff"]
    # Sloping hillside vertical overburden above tunnel: 50 m upslope decreasing to 24 m downslope
    cover_mima = np.clip(37.0 - 13.0 * np.tan(AY), 18.0, 55.0)
    L_mima = cover_mima / np.maximum(cos_zen, 0.25)
    X0_mima = L_mima * 100.0 * 2.70
    Xv_mima = X0_mima.copy()
    Xv_mima[24:31, 24:31] = np.maximum(X0_mima[24:31, 24:31] - 6.0 * 100.0 * 2.70, 500.0)
    f0_mima = tm_limestone.transmitted_flux(X0_mima, cos_zen)
    fv_mima = tm_limestone.transmitted_flux(Xv_mima, cos_zen)
    rate0_mima = f0_mima * 1.15 * A_mima * omega * DAY_SECONDS
    ratev_mima = (fv_mima + 0.15 * f0_mima) * A_mima * omega * DAY_SECONDS
    total_rate_mima = float(np.sum(rate0_mima))
    t_2M_mima = 2.0e6 / max(total_rate_mima, 1.0)
    benchmarks.append(
        {
            "campaign": "Temperino Mine (MIMA)",
            "citation": "Borselli et al. (2022)",
            "orientation": "Vertical (0 deg)",
            "stopping_criterion": "2M reconstructed tracks",
            "published_exposure_days": 60.0,
            "predicted_days": float(t_2M_mima),
            "rel_diff_pct": float((t_2M_mima - 60.0) / 60.0 * 100.0),
            "event_rate_per_day": total_rate_mima,
            "glrt_z_at_published": float(glrt_2d_significance(ratev_mima * 60.0, rate0_mima * 60.0)),
        }
    )

    # 2. Mt. Echia (Saracino et al., 2017, Fig. 5): horizontal MU-RAY (1.0 m^2, H = 0.50 m,
    # beta = 0 deg) inside Bourbon Tunnel beneath ~32-44 m sloping yellow tuff (rho = 1.71 g/cm^3),
    # recording ~14M acquired triggers in 26-day pilot.
    hodo_muray = Hodoscope(
        area_m2=1.0, plane_sep_m=0.50, efficiency=0.90, background_frac=0.15, beta_x_rad=0.0, beta_y_rad=0.0
    )
    A_muray = hodo_muray.effective_area_and_grads(dirs)["A_eff"]
    cover_echia = np.clip(36.0 - 8.0 * np.tan(AY), 22.0, 48.0)
    L_echia = cover_echia / np.maximum(cos_zen, 0.25)
    X0_echia = L_echia * 100.0 * 1.71
    Xv_echia = X0_echia.copy()
    Xv_echia[24:31, 24:31] = np.maximum(X0_echia[24:31, 24:31] - 7.0 * 100.0 * 1.71, 500.0)
    f0_echia = tm_tuff.transmitted_flux(X0_echia, cos_zen)
    fv_echia = tm_tuff.transmitted_flux(Xv_echia, cos_zen)
    rate0_echia = f0_echia * 1.15 * A_muray * omega * DAY_SECONDS
    ratev_echia = (fv_echia + 0.15 * f0_echia) * A_muray * omega * DAY_SECONDS
    total_rate_echia = float(np.sum(rate0_echia))
    t_14M_echia = 14.0e6 / max(total_rate_echia, 1.0)
    benchmarks.append(
        {
            "campaign": "Mt. Echia (MU-RAY)",
            "citation": "Saracino et al. (2017)",
            "orientation": "Horizontal (0 deg)",
            "stopping_criterion": "14M acquired triggers",
            "published_exposure_days": 26.0,
            "predicted_days": float(t_14M_echia),
            "rel_diff_pct": float((t_14M_echia - 26.0) / 26.0 * 100.0),
            "event_rate_per_day": total_rate_echia,
            "glrt_z_at_published": float(glrt_2d_significance(ratev_echia * 26.0, rate0_echia * 26.0)),
        }
    )

    # 3. ScanPyramids North Face Corridor (Procureur et al., 2023): emulsion stack (0.19 m^2,
    # H = 0.05 m, tilted 50 deg from vertical toward the North Face Chevron) viewing the 2.2 m
    # corridor behind ~28 m limestone masonry (rho = 2.20 g/cm^3), computing exact world-frame
    # ray zenith for every local detector direction.
    ax_n = np.linspace(-30.0, 30.0, 31)
    AXn, AYn = np.meshgrid(np.radians(ax_n), np.radians(ax_n), indexing="xy")
    omega_n = grid_solid_angle_map(ax_n, ax_n, 2.0, exact=True)
    # Local detector-frame directions rotated by 50 deg tilt into world coordinates
    d_loc = np.stack([np.tan(AXn), np.tan(AYn), np.ones_like(AXn)], axis=-1)
    d_loc = d_loc / np.linalg.norm(d_loc, axis=-1, keepdims=True)
    hodo_nfc = Hodoscope(
        area_m2=0.19, plane_sep_m=0.05, efficiency=0.90, background_frac=0.12, beta_y_rad=np.radians(50.0)
    )
    ux_n, uy_n, n_n, _ = hodo_nfc.local_frame_and_grads(0.0, np.radians(50.0))
    dirs_world_n = (
        d_loc[..., 0:1] * ux_n[None, None, :]
        + d_loc[..., 1:2] * uy_n[None, None, :]
        + d_loc[..., 2:3] * n_n[None, None, :]
    )
    cos_zen_n = np.clip(dirs_world_n[..., 2], 0.10, 1.0)  # Exact world-frame zenith cosine
    A_nfc = hodo_nfc.effective_area_and_grads(dirs_world_n)["A_eff"]
    X0_nfc = np.full(AXn.shape, 28.0 * 100.0 * 2.20)
    Xv_nfc = X0_nfc.copy()
    Xv_nfc[15:17, 13:18] = (28.0 - 2.2) * 100.0 * 2.20
    f0_nfc = tm_limestone.transmitted_flux(X0_nfc, cos_zen_n)
    fv_nfc = tm_limestone.transmitted_flux(Xv_nfc, cos_zen_n)
    rate0_nfc = f0_nfc * 1.12 * A_nfc * omega_n * DAY_SECONDS
    ratev_nfc = (fv_nfc + 0.12 * f0_nfc) * A_nfc * omega_n * DAY_SECONDS

    r0_pix_nfc = float(rate0_nfc[15, 15])
    rv_pix_nfc = float(ratev_nfc[15, 15])
    eta_nfc = float(tm_limestone.elasticity(28.0 * 100.0 * 2.20, float(cos_zen_n[15, 15])))
    t_5sig_nfc = exposure_for_significance(rv_pix_nfc, r0_pix_nfc, eps_b=0.008 * eta_nfc, target_z=5.0)
    benchmarks.append(
        {
            "campaign": "ScanPyramids NFC (Emulsion)",
            "citation": "Procureur et al. (2023)",
            "orientation": "Tilted (50 deg)",
            "stopping_criterion": "5-sigma initial excess",
            "published_exposure_days": 67.0,
            "predicted_days": float(t_5sig_nfc),
            "rel_diff_pct": float((t_5sig_nfc - 67.0) / 67.0 * 100.0),
            "event_rate_per_day": float(np.sum(rate0_nfc)),
            "glrt_z_at_published": float(glrt_2d_significance(ratev_nfc * 67.0, rate0_nfc * 67.0)),
        }
    )

    return benchmarks
