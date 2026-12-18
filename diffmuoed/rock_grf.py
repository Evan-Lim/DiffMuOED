"""3D Gaussian Random Field (GRF) rock-density heterogeneity covariance,
Schur-complement spatial calibration, dual-view parallax fusion,
and Tarantola Bayesian joint muography-microgravimetry inversion.
"""

from __future__ import annotations

import numpy as np


_N_GL_RAY = 48
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_N_GL_RAY)


class GRFCovarianceModel:
    """Compute ray-to-ray opacity covariance C_X from a 3D isotropic GRF.

    Supports three isotropic covariance kernels:
      - "gaussian" (squared-exponential, nu -> inf):
            sigma_rho^2 * exp(-r^2 / (2 L_corr^2))
      - "matern32" (Matern nu = 3/2, C^1 rough realizations):
            sigma_rho^2 * (1 + sqrt(3) r / L_corr) * exp(-sqrt(3) r / L_corr)
      - "exponential" (Matern nu = 1/2, C^0 fractured rock realizations):
            sigma_rho^2 * exp(-r / L_corr)

    Integrated along each ray's rock chord [t_enter, t_exit] via 48-node
    Gauss-Legendre double quadrature, yielding positive semi-definite C_X in (g/cm^2)^2.
    """

    def __init__(self, sigma_rho_g_cm3: float = 0.10, kernel: str = "gaussian"):
        if kernel not in ("gaussian", "matern32", "exponential"):
            raise ValueError(f"Unsupported GRF kernel: {kernel}")
        self.sigma_rho = float(sigma_rho_g_cm3)
        self.kernel = str(kernel)

    def build_ray_covariance(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
        t_enter: np.ndarray,
        t_exit: np.ndarray,
        L_corr_m: float,
    ) -> np.ndarray:
        """Build exact ray-integrated opacity covariance matrix C_X of shape (N, N).

        Parameters
        ----------
        origins : (N, 3) array
        directions : (N, 3) unit vectors
        t_enter, t_exit : (N,) rock entry/exit chord positions in metres
        L_corr_m : correlation length in metres
        """
        o = np.asarray(origins, dtype=float)
        d = np.asarray(directions, dtype=float)
        ten = np.asarray(t_enter, dtype=float)
        tex = np.asarray(t_exit, dtype=float)
        n_rays = len(ten)
        L_rock = np.maximum(tex - ten, 0.0)

        # Map _N_GL_RAY Gauss-Legendre nodes onto each ray chord [t_enter_i, t_exit_i]
        # Convert metres -> cm (factor 100) in weights for (g/cm^2)^2 units
        half = 0.5 * L_rock[:, None]
        mid = 0.5 * (ten + tex)[:, None]
        ts = mid + half * _GL_X[None, :]  # (N, _N_GL_RAY)
        pts = o[:, None, :] + ts[:, :, None] * d[:, None, :]  # (N, _N_GL_RAY, 3)
        wts = half * _GL_W[None, :] * 100.0  # (N, _N_GL_RAY) in cm

        # Vectorized pairwise squared distances across all (i, a) and (j, b)
        p_flat = pts.reshape(-1, 3)
        diff = p_flat[:, None, :] - p_flat[None, :, :]
        dist2 = np.sum(diff ** 2, axis=-1)
        Lc = float(L_corr_m)
        if self.kernel == "gaussian":
            ker = (self.sigma_rho ** 2) * np.exp(-0.5 * dist2 / (Lc ** 2))
        elif self.kernel == "matern32":
            r = np.sqrt(np.maximum(dist2, 0.0))
            s = np.sqrt(3.0) * r / Lc
            ker = (self.sigma_rho ** 2) * (1.0 + s) * np.exp(-s)
        else:  # exponential (Matern nu = 1/2)
            r = np.sqrt(np.maximum(dist2, 0.0))
            ker = (self.sigma_rho ** 2) * np.exp(-r / Lc)

        # Contract with chord weights along blocks of _N_GL_RAY
        W_mat = np.zeros((n_rays, n_rays * _N_GL_RAY), dtype=float)
        for i in range(n_rays):
            W_mat[i, i * _N_GL_RAY : (i + 1) * _N_GL_RAY] = wts[i]

        C_X = W_mat @ ker @ W_mat.T
        # Symmetrize cleanly against floating-point roundoff
        return 0.5 * (C_X + C_X.T)


class DualViewGRFAnalysis:
    """Quantify uncalibrated, single-view Schur-calibrated, and dual-view
    orthogonal parallax fractional density error across correlation length L_corr.
    """

    def __init__(
        self,
        target,
        det_a: tuple[float, float, float] = (0.0, -40.0, 3.0),
        det_b: tuple[float, float, float] = (-40.0, 0.0, 3.0),
        sigma_rho: float = 0.10,
        ray_stat_rel_opacity_err: float = 0.005,
        kernel: str = "gaussian",
    ):
        self.target = target
        self.det_a = np.asarray(det_a, dtype=float)
        self.det_b = np.asarray(det_b, dtype=float)
        self.sigma_rho = float(sigma_rho)
        self.ray_stat_rel_opacity_err = float(ray_stat_rel_opacity_err)
        self.kernel = str(kernel)
        self.grf = GRFCovarianceModel(sigma_rho_g_cm3=sigma_rho, kernel=self.kernel)

    def _build_station_rays(
        self, origin: np.ndarray, void_centre: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build 1 central chamber ray + 16 surrounding off-chamber calibration rays."""
        d_c = void_centre - origin
        d_c = d_c / np.linalg.norm(d_c)

        # Construct two orthogonal tangent axes around central ray
        up = np.array([0.0, 0.0, 1.0])
        u1 = np.cross(up, d_c)
        u1 = u1 / np.linalg.norm(u1)
        u2 = np.cross(d_c, u1)

        dirs = [d_c]
        # Ring of off-chamber calibration rays at 12 deg and 22 deg
        for ang_deg in (12.0, 22.0):
            tan_a = np.tan(np.radians(ang_deg))
            for k in range(8):
                phi = 2.0 * np.pi * k / 8.0
                v = d_c + tan_a * (np.cos(phi) * u1 + np.sin(phi) * u2)
                dirs.append(v / np.linalg.norm(v))

        dirs_arr = np.asarray(dirs, dtype=float)
        res = self.target.without_void().opacity_and_grads(origin, dirs_arr, include_void=False)
        op = res["opacity"]
        # Retain the central chamber ray (index 0) and all off-chamber calibration rays
        # that intersect rock (> 500 g/cm^2) so exterior placements never produce singular C_oo.
        keep = [0] + [i for i in range(1, len(op)) if op[i] > 500.0]
        origins_arr = np.repeat(origin[None, :], len(keep), axis=0)
        return (
            origins_arr,
            dirs_arr[keep],
            res["t_enter_m"][keep],
            res["t_exit_m"][keep],
            op[keep],
        )

    def evaluate_resonance_curve(
        self, L_corr_list: np.ndarray | list[float]
    ) -> dict[str, np.ndarray]:
        """Evaluate fractional residual density uncertainty (%) vs L_corr (m)."""
        Ls = np.asarray(L_corr_list, dtype=float)
        vc = self.target.void_centre

        oa, da, ten_a, tex_a, op_a = self._build_station_rays(self.det_a, vc)
        ob, db, ten_b, tex_b, op_b = self._build_station_rays(self.det_b, vc)

        n_a = len(da)
        origins_all = np.vstack([oa, ob])
        dirs_all = np.vstack([da, db])
        ten_all = np.concatenate([ten_a, ten_b])
        tex_all = np.concatenate([tex_a, tex_b])
        op_all = np.concatenate([op_a, op_b])

        # Target chamber ray indices: 0 (view A) and n_a (view B)
        # Off-chamber calibration rays: 1..n_a-1 (view A) and n_a+1..end (view B)
        idx_c1 = [0]
        idx_o1 = list(range(1, n_a))
        idx_c2 = [0, n_a]
        idx_o2 = list(range(1, n_a)) + list(range(n_a + 1, len(op_all)))

        uncal_pct = np.empty_like(Ls)
        view1_pct = np.empty_like(Ls)
        view2_pct = np.empty_like(Ls)
        cross_corr = np.empty_like(Ls)

        stat_var_all = (self.ray_stat_rel_opacity_err * op_all) ** 2

        for k, Lc in enumerate(Ls):
            C_X = self.grf.build_ray_covariance(origins_all, dirs_all, ten_all, tex_all, Lc)
            # Single-view uncalibrated fractional density uncertainty on central ray
            sig_uncal = np.sqrt(C_X[0, 0]) / op_all[0]
            uncal_pct[k] = 100.0 * sig_uncal

            # Single-view Schur complement: C_{c|o} = C_cc - C_co (C_oo + C_stat)^-1 C_oc
            C_cc1 = C_X[np.ix_(idx_c1, idx_c1)]
            C_co1 = C_X[np.ix_(idx_c1, idx_o1)]
            C_oo1 = C_X[np.ix_(idx_o1, idx_o1)] + np.diag(stat_var_all[idx_o1])
            C_cond1 = C_cc1 - C_co1 @ np.linalg.solve(C_oo1, C_co1.T)
            view1_pct[k] = 100.0 * np.sqrt(max(float(C_cond1[0, 0]), 0.0)) / op_all[0]

            # Dual-view Schur complement + GLS fusion of fractional density perturbation on the two orthogonal rays
            C_cc2 = C_X[np.ix_(idx_c2, idx_c2)]
            C_co2 = C_X[np.ix_(idx_c2, idx_o2)]
            C_oo2 = C_X[np.ix_(idx_o2, idx_o2)] + np.diag(stat_var_all[idx_o2])
            C_cond2 = C_cc2 - C_co2 @ np.linalg.solve(C_oo2, C_co2.T)

            # Convert to fractional density covariance Sigma_rho = diag(1/op) C_cond2 diag(1/op)
            inv_op = np.diag([1.0 / op_all[0], 1.0 / op_all[n_a]])
            Sigma_rho = inv_op @ C_cond2 @ inv_op
            cross_corr[k] = float(
                Sigma_rho[0, 1] / np.sqrt(max(Sigma_rho[0, 0] * Sigma_rho[1, 1], 1.0e-30))
            )
            # GLS variance of common-mode fractional anomaly across the two intersecting lines of sight:
            # 1 / (1^T Sigma_rho^-1 1)
            ones = np.ones(2, dtype=float)
            var_gls = 1.0 / float(ones @ np.linalg.solve(Sigma_rho + 1.0e-12 * np.eye(2), ones))
            view2_pct[k] = 100.0 * np.sqrt(max(var_gls, 0.0))

        return {
            "L_corr_m": Ls,
            "uncalibrated_pct": uncal_pct,
            "single_view_pct": view1_pct,
            "dual_view_pct": view2_pct,
            "parallax_cross_corr": cross_corr,
        }


class TarantolaJointGravimetry:
    """Tarantola (2005) Bayesian joint muography and surface microgravimetry
    inversion for suppressing long-wavelength and cavity-scale GRF ambiguity.

    Models discretized 3D rock density anomalies m = delta_rho(x, y, z) under a
    3D GRF prior C_m(L_corr) observed jointly by muographic ray opacity projections
    G_mu and surface vertical microgravimetry sensors G_g (Barnoud et al., 2019;
    Cosburn et al., 2019).
    """

    def __init__(
        self,
        target,
        det_a: tuple[float, float, float] = (0.0, -40.0, 3.0),
        det_b: tuple[float, float, float] = (-40.0, 0.0, 3.0),
        sigma_rho: float = 0.10,
        grav_noise_uGal: float = 12.0,
        muon_rel_opacity_err: float = 0.005,
    ):
        self.target = target
        self.det_a = np.asarray(det_a, dtype=float)
        self.det_b = np.asarray(det_b, dtype=float)
        self.sigma_rho = float(sigma_rho)
        self.grav_noise_uGal = float(grav_noise_uGal)
        self.muon_rel_opacity_err = float(muon_rel_opacity_err)

        # Build coarse 3D voxel discretization inside the solid pyramid
        xs = np.linspace(-80.0, 80.0, 7)
        ys = np.linspace(-80.0, 80.0, 7)
        zs = np.linspace(15.0, 110.0, 5)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        # Keep voxels strictly inside solid pyramid
        half_z = 0.5 * target.base * (1.0 - pts[:, 2] / target.height)
        inside = (np.abs(pts[:, 0]) < half_z) & (np.abs(pts[:, 1]) < half_z)
        self.voxel_centres = pts[inside]
        self.voxel_vol_m3 = 26.7 * 26.7 * 23.75
        self.n_vox = len(self.voxel_centres)

        # Surface microgravimetry stations across accessible perimeter & flank
        gx = np.linspace(-100.0, 100.0, 5)
        gy = np.linspace(-100.0, 100.0, 5)
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        g_pts = np.column_stack([GX.ravel(), GY.ravel(), np.full(GX.size, 2.0)])
        self.grav_stations = g_pts

        # Gravity Green's matrix G_g: vertical g_z in microGal per (g/cm^3)
        # g_z = G_grav * dM * dz / r^3; 1 g/cm^3 = 1000 kg/m^3; 1 m/s^2 = 1e8 uGal
        G_const = 6.67430e-11
        factor = G_const * 1000.0 * self.voxel_vol_m3 * 1.0e8  # uGal * m^2 / (g/cm^3)
        diff = self.voxel_centres[None, :, :] - self.grav_stations[:, None, :]  # (N_g, N_v, 3)
        r2 = np.sum(diff ** 2, axis=-1) + 4.0 ** 2  # soften core at voxel scale
        dz = diff[:, :, 2]
        self.G_grav = factor * dz / (r2 ** 1.5)

        # Build dual-view off-chamber calibration ray sensitivity matrix G_mu
        # Use same ray bundle as DualViewGRFAnalysis and compute discrete chord weights
        grf_helper = DualViewGRFAnalysis(target, det_a=det_a, det_b=det_b, sigma_rho=sigma_rho)
        vc = target.void_centre
        oa, da, ten_a, tex_a, op_a = grf_helper._build_station_rays(self.det_a, vc)
        ob, db, ten_b, tex_b, op_b = grf_helper._build_station_rays(self.det_b, vc)
        n_a = len(da)
        origins_all = np.vstack([oa, ob])
        dirs_all = np.vstack([da, db])
        ten_all = np.concatenate([ten_a, ten_b])
        tex_all = np.concatenate([tex_a, tex_b])
        op_all = np.concatenate([op_a, op_b])

        # Exclude target chamber rays (0, n_a) from calibration data; keep all off-chamber rays
        idx_o = list(range(1, n_a)) + list(range(n_a + 1, len(op_all)))
        self.target_ray_origins = origins_all[[0, n_a]]
        self.target_ray_dirs = dirs_all[[0, n_a]]
        self.target_ray_ten = ten_all[[0, n_a]]
        self.target_ray_tex = tex_all[[0, n_a]]
        self.target_ray_op = op_all[[0, n_a]]

        # Compute Gauss-Legendre points along off-chamber and target rays to project voxel weights
        self.off_origins = origins_all[idx_o]
        self.off_dirs = dirs_all[idx_o]
        self.off_ten = ten_all[idx_o]
        self.off_tex = tex_all[idx_o]
        self.off_op = op_all[idx_o]

    def evaluate_joint_curve(self, L_corr_list: np.ndarray | list[float]) -> dict[str, np.ndarray]:
        """Compute posterior fractional rock-density uncertainty on the dual-view target
        when combining off-chamber muography with surface microgravimetry across L_corr.
        """
        Ls = np.asarray(L_corr_list, dtype=float)
        joint_pct = np.empty_like(Ls)
        muon_only_pct = np.empty_like(Ls)

        # Build Tarantola covariance directly via continuous ray-voxel & ray-ray kernels
        # Use off-chamber rays + surface gravimetry stations jointly to condition target rays
        diff_vox = self.voxel_centres[:, None, :] - self.voxel_centres[None, :, :]
        dist2_vv = np.sum(diff_vox ** 2, axis=-1)

        # Precompute ray quadrature nodes for target and off-chamber rays
        def _ray_nodes(origins, dirs, ten, tex):
            L = np.maximum(tex - ten, 0.0)
            half = 0.5 * L[:, None]
            mid = 0.5 * (ten + tex)[:, None]
            ts = mid + half * _GL_X[None, :]
            pts = origins[:, None, :] + ts[:, :, None] * dirs[:, None, :]
            wts = half * _GL_W[None, :] * 100.0
            return pts, wts

        pts_t, wts_t = _ray_nodes(self.target_ray_origins, self.target_ray_dirs, self.target_ray_ten, self.target_ray_tex)
        pts_o, wts_o = _ray_nodes(self.off_origins, self.off_dirs, self.off_ten, self.off_tex)

        # Precompute distances between ray nodes and voxel centres for exact gravimetric cross-covariance
        pts_t_flat = pts_t.reshape(-1, 3)
        pts_o_flat = pts_o.reshape(-1, 3)
        d2_tv = np.sum((pts_t_flat[:, None, :] - self.voxel_centres[None, :, :]) ** 2, axis=-1)
        d2_ov = np.sum((pts_o_flat[:, None, :] - self.voxel_centres[None, :, :]) ** 2, axis=-1)
        d2_tt = np.sum((pts_t_flat[:, None, :] - pts_t_flat[None, :, :]) ** 2, axis=-1)
        d2_oo = np.sum((pts_o_flat[:, None, :] - pts_o_flat[None, :, :]) ** 2, axis=-1)
        d2_to = np.sum((pts_t_flat[:, None, :] - pts_o_flat[None, :, :]) ** 2, axis=-1)

        def _block_contract(K_flat, w_left, w_right):
            nl, nr = w_left.shape[0], w_right.shape[0]
            Wl = np.zeros((nl, nl * _N_GL_RAY), dtype=float)
            Wr = np.zeros((nr, nr * _N_GL_RAY), dtype=float)
            for i in range(nl):
                Wl[i, i * _N_GL_RAY : (i + 1) * _N_GL_RAY] = w_left[i]
            for j in range(nr):
                Wr[j, j * _N_GL_RAY : (j + 1) * _N_GL_RAY] = w_right[j]
            return Wl @ K_flat @ Wr.T

        def _left_contract(K_flat, w_left):
            nl = w_left.shape[0]
            Wl = np.zeros((nl, nl * _N_GL_RAY), dtype=float)
            for i in range(nl):
                Wl[i, i * _N_GL_RAY : (i + 1) * _N_GL_RAY] = w_left[i]
            return Wl @ K_flat

        C_stat_mu = np.diag((self.muon_rel_opacity_err * self.off_op) ** 2)
        C_stat_g = np.diag(np.full(len(self.grav_stations), self.grav_noise_uGal ** 2))
        ones = np.ones(2, dtype=float)
        inv_op = np.diag(1.0 / self.target_ray_op)

        for k, Lc in enumerate(Ls):
            s2 = self.sigma_rho ** 2
            denom = 2.0 * (float(Lc) ** 2)

            C_m = s2 * np.exp(-dist2_vv / denom)
            C_tt = _block_contract(s2 * np.exp(-d2_tt / denom), wts_t, wts_t)
            C_oo = _block_contract(s2 * np.exp(-d2_oo / denom), wts_o, wts_o)
            C_to = _block_contract(s2 * np.exp(-d2_to / denom), wts_t, wts_o)

            # Ray-to-voxel cross-covariance -> ray-to-gravity covariance via G_grav
            C_tv = _left_contract(s2 * np.exp(-d2_tv / denom), wts_t)
            C_ov = _left_contract(s2 * np.exp(-d2_ov / denom), wts_o)
            C_tg = C_tv @ self.G_grav.T
            C_og = C_ov @ self.G_grav.T
            C_gg = self.G_grav @ C_m @ self.G_grav.T

            # Muon-only dual-view Schur residual
            C_cond_mu = C_tt - C_to @ np.linalg.solve(C_oo + C_stat_mu, C_to.T)
            Sig_mu = inv_op @ C_cond_mu @ inv_op
            var_mu = 1.0 / float(ones @ np.linalg.solve(Sig_mu + 1.0e-12 * np.eye(2), ones))
            muon_only_pct[k] = 100.0 * np.sqrt(max(var_mu, 0.0))

            # Joint Tarantola block conditioning: data d = [off-ray muons, surface gravity]
            C_dd = np.block([
                [C_oo + C_stat_mu, C_og],
                [C_og.T, C_gg + C_stat_g],
            ])
            C_td = np.hstack([C_to, C_tg])
            C_cond_joint = C_tt - C_td @ np.linalg.solve(C_dd, C_td.T)
            Sig_joint = inv_op @ C_cond_joint @ inv_op
            var_joint = 1.0 / float(ones @ np.linalg.solve(Sig_joint + 1.0e-12 * np.eye(2), ones))
            joint_pct[k] = 100.0 * np.sqrt(max(var_joint, 0.0))

        return {
            "L_corr_m": Ls,
            "muon_only_pct": muon_only_pct,
            "joint_gravimetry_pct": joint_pct,
        }
