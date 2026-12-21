"""Detector acceptance geometry, exact tangent-plane solid angles,
tilted two-plane hodoscope acceptance with exact analytic gradients,
and MCS/tracker angular PSF convolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .geometry import _softplus


def small_angle_solid_angle(step_deg: float) -> float:
    """Legacy small-angle pixel solid angle (delta_theta_rad)^2."""
    return float(np.radians(step_deg) ** 2)


def exact_pixel_solid_angle(ax_rad: np.ndarray | float, ay_rad: np.ndarray | float, step_rad: float) -> np.ndarray | float:
    """Exact tangent-plane Jacobian solid angle element times d_ax d_ay.

    For camera direction d(ax, ay) = (tan ax, tan ay, 1) / norm, the exact
    differential solid angle is dOmega = sec^2(ax) sec^2(ay) / (1 + tan^2 ax + tan^2 ay)^(3/2) dax day.
    """
    ax = np.asarray(ax_rad, dtype=float)
    ay = np.asarray(ay_rad, dtype=float)
    tx = np.tan(ax)
    ty = np.tan(ay)
    sec2_x = 1.0 + tx ** 2
    sec2_y = 1.0 + ty ** 2
    norm3 = (1.0 + tx ** 2 + ty ** 2) ** 1.5
    omega = (sec2_x * sec2_y / norm3) * (float(step_rad) ** 2)
    return float(omega.reshape(())) if (np.ndim(ax_rad) == 0 and np.ndim(ay_rad) == 0) else omega


def exact_spherical_cell_integral(ax_rad: float, ay_rad: float, step_rad: float, n_gl: int = 8) -> float:
    """High-precision 2D Gauss-Legendre integral of the exact solid angle over
    a pixel [ax - step/2, ax + step/2] x [ay - step/2, ay + step/2].
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    half = 0.5 * step_rad
    ax_pts = ax_rad + half * nodes
    ay_pts = ay_rad + half * nodes
    AX, AY = np.meshgrid(ax_pts, ay_pts, indexing="xy")
    W = np.outer(weights, weights)
    tx, ty = np.tan(AX), np.tan(AY)
    jac = (1.0 + tx ** 2) * (1.0 + ty ** 2) / ((1.0 + tx ** 2 + ty ** 2) ** 1.5)
    return float(np.sum(W * jac) * (half ** 2))


def grid_solid_angle_map(ax_deg: np.ndarray, ay_deg: np.ndarray, step_deg: float, exact: bool = True) -> np.ndarray:
    """Return solid angle array of shape (len(ay_deg), len(ax_deg))."""
    if not exact:
        return np.full((len(ay_deg), len(ax_deg)), small_angle_solid_angle(step_deg), dtype=float)
    AX, AY = np.meshgrid(np.radians(ax_deg), np.radians(ay_deg), indexing="xy")
    return exact_pixel_solid_angle(AX, AY, np.radians(step_deg))


def convolve_psf_2d(counts: np.ndarray, sigma_pixels: float) -> np.ndarray:
    """Convolve a 2D count map with an isotropic Gaussian angular PSF."""
    if sigma_pixels <= 0.0:
        return np.asarray(counts, dtype=float)
    return gaussian_filter(np.asarray(counts, dtype=float), sigma=float(sigma_pixels), mode="nearest")


def hit_angular_resolution_rad(
    cos_rel: float | np.ndarray,
    plane_sep_m: float,
    hit_sigma_m: float = 0.002,
) -> float | np.ndarray:
    """Two-plane hit-position angular resolution sigma_alpha = sqrt(2) * sigma_x / H * cos^2(alpha).

    Follows standard two-plane slope propagation dm = sqrt(2)*sigma_x/H and
    d(alpha) = cos^2(alpha)*dm (Giammanco et al., 2025; Lesparre et al., 2010).
    """
    c2 = np.asarray(cos_rel, dtype=float) ** 2
    res = (np.sqrt(2.0) * float(hit_sigma_m) / max(float(plane_sep_m), 1.0e-3)) * c2
    return float(res.reshape(())) if np.ndim(cos_rel) == 0 else res


def _gaussian_kernel_1d_and_grad(sigma_pix: float, half_width: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Normalized 1D discrete Gaussian kernel k_m(sigma) and exact dk_m/d(sigma)."""
    s = max(float(sigma_pix), 1.0e-3)
    m = np.arange(-half_width, half_width + 1, dtype=float)
    m2 = m ** 2
    w = np.exp(-0.5 * m2 / (s ** 2))
    w_sum = float(np.sum(w))
    k = w / w_sum
    mean_m2 = float(np.sum(m2 * k))
    dk_ds = ((m2 - mean_m2) / (s ** 3)) * k
    return k, dk_ds


def _conv1d_axis(arr: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """Zero-padded 1D correlation/convolution with symmetric kernel k along axis."""
    pad = len(k) // 2
    if pad == 0:
        return arr * k[0]
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (pad, pad)
    padded = np.pad(arr, pad_width, mode="edge")
    out = np.zeros_like(arr, dtype=float)
    n = arr.shape[axis]
    for j, w in enumerate(k):
        sl = [slice(None)] * arr.ndim
        sl[axis] = slice(j, j + n)
        out += w * padded[tuple(sl)]
    return out


def _conv1d_axis_adjoint(adj_out: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """Exact reverse-mode transpose of _conv1d_axis (edge-padded symmetric 1D blur)."""
    pad = len(k) // 2
    if pad == 0:
        return adj_out * k[0]
    n = adj_out.shape[axis]
    padded_shape = list(adj_out.shape)
    padded_shape[axis] = n + 2 * pad
    adj_padded = np.zeros(padded_shape, dtype=float)
    for j, w in enumerate(k):
        sl = [slice(None)] * adj_out.ndim
        sl[axis] = slice(j, j + n)
        adj_padded[tuple(sl)] += w * adj_out
    # Fold edge padding back onto boundary indices 0 and n-1
    sl_core = [slice(None)] * adj_out.ndim
    sl_core[axis] = slice(pad, pad + n)
    adj_in = adj_padded[tuple(sl_core)].copy()
    sl_lo = [slice(None)] * adj_out.ndim
    sl_lo[axis] = slice(0, pad)
    sl_0 = [slice(None)] * adj_out.ndim
    sl_0[axis] = 0
    adj_in[tuple(sl_0)] += np.sum(adj_padded[tuple(sl_lo)], axis=axis)
    sl_hi = [slice(None)] * adj_out.ndim
    sl_hi[axis] = slice(pad + n, n + 2 * pad)
    sl_end = [slice(None)] * adj_out.ndim
    sl_end[axis] = n - 1
    adj_in[tuple(sl_end)] += np.sum(adj_padded[tuple(sl_hi)], axis=axis)
    return adj_in


def differentiable_psf_blur_2d(
    img: np.ndarray,
    sigma_pix: float,
    half_width: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply separable 2D Gaussian PSF blur and return (blurred, d_blurred / d_sigma_pix)."""
    k, dk = _gaussian_kernel_1d_and_grad(sigma_pix, half_width=half_width)
    tmp = _conv1d_axis(img, k, axis=1)
    blurred = _conv1d_axis(tmp, k, axis=0)
    dtmp = _conv1d_axis(img, dk, axis=1)
    dblurred = _conv1d_axis(dtmp, k, axis=0) + _conv1d_axis(tmp, dk, axis=0)
    return blurred, dblurred


def adjoint_psf_blur_2d(
    adj_blurred: np.ndarray,
    sigma_pix: float,
    half_width: int = 4,
) -> np.ndarray:
    """Exact reverse-mode transpose of differentiable_psf_blur_2d wrt input image."""
    k, _ = _gaussian_kernel_1d_and_grad(sigma_pix, half_width=half_width)
    adj_tmp = _conv1d_axis_adjoint(adj_blurred, k, axis=0)
    return _conv1d_axis_adjoint(adj_tmp, k, axis=1)


@dataclass
class Hodoscope:
    """Two-plane rectangular tracking hodoscope with pose tilt, coincidence
    acceptance, planar foreshortening, tracking efficiency, and soft background.

    Orientation parameterization:
        beta_x : east-west tilt rotation around global y-axis (radians, +tilts normal toward +x)
        beta_y : north-south tilt rotation around global x-axis (radians, +tilts normal toward +y)
    The detector plane normal n_det(beta_x, beta_y) points toward (sin bx, cos bx sin by, cos bx cos by)
    with local orthonormal tangent axes u_x, u_y so world directions d map cleanly
    into local detector coordinates (d . u_x, d . u_y, d . n_det).
    """

    area_m2: float = 0.25
    plane_sep_m: float = 0.50
    efficiency: float = 0.90
    background_frac: float = 0.15
    beta_x_rad: float = 0.0
    beta_y_rad: float = 0.0
    angular_psf_deg: float = 0.0
    smooth_eps: float = 0.0

    @property
    def side_length_m(self) -> float:
        return float(np.sqrt(self.area_m2))

    def local_frame_and_grads(
        self, beta_x: float, beta_y: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
        """Orthonormal detector frame (u_x, u_y, n_det) and exact derivatives
        with respect to (beta_x, beta_y).

        Using Ry(beta_x) @ Rx(-beta_y):
            u_x = (cos bx, 0, -sin bx)
            u_y = (sin bx sin by, cos by, cos bx sin by)
            n   = (sin bx cos by, -sin by, cos bx cos by)
        Wait: sign convention chosen so positive beta_y tilts normal toward +y!
        With Rx(+beta_y) moving (0,0,1) -> (0, sin by, cos by) and Ry(beta_x) rotating
        around +y moving (0,0,1) -> (sin bx, 0, cos bx):
            Let R = Ry(beta_x) @ Rx(-beta_y):
            Rx(-by) * (0,0,1) = (0, sin by, cos by)
            Ry(bx) * (0, sin by, cos by) = (sin bx cos by, sin by, cos bx cos by).
        Let's check orthonormality:
            u_x = (cos bx, 0, -sin bx)
            u_y = (-sin bx sin by, cos by, -cos bx sin by)
            n   = (sin bx cos by, sin by, cos bx cos by)
        Verify u_x . u_y = 0, u_x . n = 0, u_y . n = 0, |u_x|=|u_y|=|n|=1!
        """
        sbx, cbx = np.sin(beta_x), np.cos(beta_x)
        sby, cby = np.sin(beta_y), np.cos(beta_y)

        u_x = np.array([cbx, 0.0, -sbx])
        u_y = np.array([-sbx * sby, cby, -cbx * sby])
        n = np.array([sbx * cby, sby, cbx * cby])

        dux_dbx = np.array([-sbx, 0.0, -cbx])
        dux_dby = np.array([0.0, 0.0, 0.0])

        duy_dbx = np.array([-cbx * sby, 0.0, sbx * sby])
        duy_dby = np.array([-sbx * cby, -sby, -cbx * cby])

        dn_dbx = np.array([cbx * cby, 0.0, -sbx * cby])
        dn_dby = np.array([-sbx * sby, cby, -cbx * sby])

        grads = {
            "u_x": (dux_dbx, dux_dby),
            "u_y": (duy_dbx, duy_dby),
            "n": (dn_dbx, dn_dby),
        }
        return u_x, u_y, n, grads

    def effective_area_and_grads(
        self,
        directions: np.ndarray,
        beta_x: float | None = None,
        beta_y: float | None = None,
        plane_sep_m: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute effective area A_eff(d) = A * eff * cos(theta_rel) * f(ax', ay')
        and exact derivatives with respect to directions, beta_x, beta_y, and plane_sep_m.
        """
        bx = self.beta_x_rad if beta_x is None else float(beta_x)
        by = self.beta_y_rad if beta_y is None else float(beta_y)
        H = self.plane_sep_m if plane_sep_m is None else float(plane_sep_m)
        L = self.side_length_m

        d = np.asarray(directions, dtype=float)
        flat_d = d.reshape(-1, 3)

        u_x, u_y, n, fgrads = self.local_frame_and_grads(bx, by)
        dx_loc = flat_d @ u_x
        dy_loc = flat_d @ u_y
        dz_loc = flat_d @ n  # cos(theta_rel)

        # Prevent division by zero behind detector plane
        dz_safe = np.maximum(dz_loc, 1.0e-3)
        tx = dx_loc / dz_safe
        ty = dy_loc / dz_safe

        # Smooth |tan alpha| = sqrt(tan^2 + eps^2) when smooth_eps > 0
        if self.smooth_eps > 0.0:
            eps_abs = max(self.smooth_eps * 0.02, 1.0e-5)
            abs_tx = np.sqrt(tx ** 2 + eps_abs ** 2)
            dabs_tx = tx / abs_tx
            abs_ty = np.sqrt(ty ** 2 + eps_abs ** 2)
            dabs_ty = ty / abs_ty

            raw_fx = 1.0 - (H / L) * abs_tx
            raw_fy = 1.0 - (H / L) * abs_ty
            fx, dfx_raw = _softplus(raw_fx, max(self.smooth_eps * 0.02, 1.0e-4))
            fy, dfy_raw = _softplus(raw_fy, max(self.smooth_eps * 0.02, 1.0e-4))
            cos_rel, dcos_raw = _softplus(dz_loc, max(self.smooth_eps * 0.01, 1.0e-4))
        else:
            abs_tx = np.abs(tx)
            dabs_tx = np.sign(tx)
            abs_ty = np.abs(ty)
            dabs_ty = np.sign(ty)
            raw_fx = 1.0 - (H / L) * abs_tx
            raw_fy = 1.0 - (H / L) * abs_ty
            fx = np.maximum(0.0, raw_fx)
            dfx_raw = np.where(raw_fx > 0.0, 1.0, 0.0)
            fy = np.maximum(0.0, raw_fy)
            dfy_raw = np.where(raw_fy > 0.0, 1.0, 0.0)
            cos_rel = np.maximum(0.0, dz_loc)
            dcos_raw = np.where(dz_loc > 0.0, 1.0, 0.0)

        geom_factor = cos_rel * fx * fy
        pref = self.area_m2 * self.efficiency
        A_eff = pref * geom_factor

        # Chain rule derivatives of geom_factor = cos_rel * fx * fy
        # d(fx)/d(tx) = - (H/L) * dabs_tx * dfx_raw
        dfx_dtx = -(H / L) * dabs_tx * dfx_raw
        dfy_dty = -(H / L) * dabs_ty * dfy_raw

        dG_ddx = cos_rel * fy * dfx_dtx * (1.0 / dz_safe)
        dG_ddy = cos_rel * fx * dfy_dty * (1.0 / dz_safe)
        dz_gate = np.where(dz_loc > 1.0e-3, 1.0, 0.0)
        dG_ddz = (
            dcos_raw * fx * fy
            + cos_rel * fy * dfx_dtx * (-tx / dz_safe) * dz_gate
            + cos_rel * fx * dfy_dty * (-ty / dz_safe) * dz_gate
        )

        # Derivatives wrt flat_d (n_rays, 3)
        dA_dd = pref * (
            dG_ddx[:, None] * u_x[None, :]
            + dG_ddy[:, None] * u_y[None, :]
            + dG_ddz[:, None] * n[None, :]
        )

        # Derivatives wrt beta_x, beta_y
        dux_dbx, dux_dby = fgrads["u_x"]
        duy_dbx, duy_dby = fgrads["u_y"]
        dn_dbx, dn_dby = fgrads["n"]

        dA_dbx = pref * (
            dG_ddx * (flat_d @ dux_dbx)
            + dG_ddy * (flat_d @ duy_dbx)
            + dG_ddz * (flat_d @ dn_dbx)
        )
        dA_dby = pref * (
            dG_ddx * (flat_d @ dux_dby)
            + dG_ddy * (flat_d @ duy_dby)
            + dG_ddz * (flat_d @ dn_dby)
        )

        # Derivative wrt plane_sep_m H
        dA_dH = pref * cos_rel * (
            fy * dfx_raw * (-abs_tx / L) + fx * dfy_raw * (-abs_ty / L)
        )

        shape = d.shape[:-1]
        return {
            "A_eff": A_eff.reshape(shape),
            "cos_rel": cos_rel.reshape(shape),
            "overlap_factor": (fx * fy).reshape(shape),
            "dA_d_dir": dA_dd.reshape(shape + (3,)),
            "dA_d_bx": dA_dbx.reshape(shape),
            "dA_d_by": dA_dby.reshape(shape),
            "dA_d_H": dA_dH.reshape(shape),
        }
