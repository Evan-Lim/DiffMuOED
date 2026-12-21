"""Analytic, tunnel, multi-void, and smooth DEM ray-tracing geometry with
exact implicit-function and chord gradients plus ground-clearance verification
for differentiable muography OED.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.interpolate import RectBivariateSpline

from .transport import RHO_AIR, RHO_LIMESTONE


def _softplus(x: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth approximation to max(x, 0) with exact derivative (sigmoid)."""
    if eps <= 0.0:
        pos = x > 0.0
        return np.where(pos, x, 0.0), np.where(pos, 1.0, 0.0)
    z = np.clip(x / eps, -60.0, 60.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    val = np.where(x / eps > 30.0, x, eps * np.log1p(np.exp(z)))
    return val, sig


def ray_sphere_chord_and_grads(
    origin: np.ndarray,
    directions: np.ndarray,
    centre: np.ndarray,
    radius: float,
    smooth_eps: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact (or soft-smoothed) ray-sphere intersection chord length and gradients.

    Computes chord length L(o, d) = 2 * sqrt(max(R^2 - b^2, 0)) along forward ray
    t >= 0, together with exact dL/d(origin) and dL/d(direction).
    """
    o = np.asarray(origin, dtype=float)
    d = np.asarray(directions, dtype=float)
    c = np.asarray(centre, dtype=float)

    v = c - o
    proj = np.sum(v * d, axis=-1)
    v2 = float(np.dot(v, v))
    b2 = np.maximum(v2 - proj ** 2, 0.0)
    rad_sq = float(radius) ** 2 - b2

    if smooth_eps > 0.0:
        u_pos, du_pos = _softplus(rad_sq, smooth_eps)
        z_fwd = np.clip(proj / 0.5, -60.0, 60.0)
        gate = 1.0 / (1.0 + np.exp(-z_fwd))
        dgate_dproj = gate * (1.0 - gate) / 0.5
        root = np.sqrt(u_pos + 1.0e-12)
        chord = 2.0 * root * gate
        dchord_d_rad_sq = (gate / root) * du_pos
        dchord_d_proj_gate = 2.0 * root * dgate_dproj
    else:
        inside = (rad_sq > 0.0) & (proj > 0.0)
        root = np.sqrt(np.where(inside, rad_sq, 0.0))
        chord = np.where(inside, 2.0 * root, 0.0)
        dchord_d_rad_sq = np.where(inside & (root > 1.0e-8), 1.0 / np.maximum(root, 1.0e-8), 0.0)
        dchord_d_proj_gate = np.zeros_like(chord)

    dL_do = (
        dchord_d_rad_sq[..., None] * (2.0 * v[None, :] - 2.0 * proj[..., None] * d)
        + dchord_d_proj_gate[..., None] * (-d)
    )
    dL_dd = (
        dchord_d_rad_sq[..., None] * (2.0 * proj[..., None] * v[None, :])
        + dchord_d_proj_gate[..., None] * v[None, :]
    )
    return chord, dL_do, dL_dd


def ray_sphere_intervals(
    origin: np.ndarray,
    directions: np.ndarray,
    centre: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact forward ray-sphere intersection intervals (t_enter, t_exit)."""
    o = np.asarray(origin, dtype=float)
    d = np.asarray(directions, dtype=float).reshape(-1, 3)
    c = np.asarray(centre, dtype=float)
    v = c - o
    proj = d @ v
    b2 = np.maximum(float(np.dot(v, v)) - proj ** 2, 0.0)
    rad_sq = float(radius) ** 2 - b2
    hit = rad_sq > 0.0
    half = np.sqrt(np.where(hit, rad_sq, 0.0))
    t0 = np.maximum(proj - half, 0.0)
    t1 = np.maximum(proj + half, 0.0)
    valid = hit & (t1 > t0)
    return np.where(valid, t0, 0.0), np.where(valid, t1, 0.0)


def ray_aabb_intervals(
    origin: np.ndarray,
    directions: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact forward ray-AABB intersection intervals (t_enter, t_exit)."""
    o = np.asarray(origin, dtype=float)
    d = np.asarray(directions, dtype=float).reshape(-1, 3)
    bmin = np.asarray(box_min, dtype=float)
    bmax = np.asarray(box_max, dtype=float)
    n_rays = d.shape[0]
    t_enter = np.zeros(n_rays, dtype=float)
    t_exit = np.full(n_rays, 1.0e9, dtype=float)

    for axis in range(3):
        da = d[:, axis]
        parallel = np.abs(da) < 1.0e-12
        out_para = parallel & ((o[axis] < bmin[axis]) | (o[axis] > bmax[axis]))
        safe_d = np.where(parallel, 1.0, da)
        t1 = (bmin[axis] - o[axis]) / safe_d
        t2 = (bmax[axis] - o[axis]) / safe_d
        lo = np.minimum(t1, t2)
        hi = np.maximum(t1, t2)
        t_enter = np.where(parallel, t_enter, np.maximum(t_enter, lo))
        t_exit = np.where(parallel, np.where(out_para, -1.0, t_exit), np.minimum(t_exit, hi))

    valid = t_exit > t_enter
    return np.where(valid, t_enter, 0.0), np.where(valid, t_exit, 0.0)


def union_void_chord_length(
    origin: np.ndarray,
    directions: np.ndarray,
    rock_t_enter: np.ndarray,
    rock_t_exit: np.ndarray,
    voids: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """Compute exact non-overlapping void chord length inside [rock_t_enter, rock_t_exit].

    Merges overlapping 1D intervals along each ray so multiple cavities never
    double-subtract rock mass even when voids intersect or overlap in 3D.
    """
    flat_d = np.asarray(directions, dtype=float).reshape(-1, 3)
    ten_r = np.asarray(rock_t_enter, dtype=float).ravel()
    tex_r = np.asarray(rock_t_exit, dtype=float).ravel()
    n_rays = flat_d.shape[0]
    if not voids:
        return np.zeros(directions.shape[:-1], dtype=float)

    all_t0 = []
    all_t1 = []
    for cx, cy, cz, rad in voids:
        t0, t1 = ray_sphere_intervals(origin, flat_d, np.array([cx, cy, cz]), float(rad))
        # Clip void interval strictly to rock chord [ten_r, tex_r]
        c0 = np.maximum(t0, ten_r)
        c1 = np.minimum(t1, tex_r)
        valid = c1 > c0
        all_t0.append(np.where(valid, c0, 0.0))
        all_t1.append(np.where(valid, c1, 0.0))

    t0_mat = np.stack(all_t0, axis=1)  # (n_rays, n_voids)
    t1_mat = np.stack(all_t1, axis=1)

    total = np.zeros(n_rays, dtype=float)
    active = np.any(t1_mat > t0_mat, axis=1)
    for idx in np.flatnonzero(active):
        row0 = t0_mat[idx]
        row1 = t1_mat[idx]
        mask = row1 > row0
        segs = sorted(zip(row0[mask].tolist(), row1[mask].tolist()))
        cur_a, cur_b = segs[0]
        acc = 0.0
        for a, b in segs[1:]:
            if a <= cur_b:
                if b > cur_b:
                    cur_b = b
            else:
                acc += cur_b - cur_a
                cur_a, cur_b = a, b
        acc += cur_b - cur_a
        total[idx] = acc

    return total.reshape(directions.shape[:-1])


def detector_frame_corners(
    origin: np.ndarray,
    beta_x_rad: float,
    beta_y_rad: float,
    side_length_m: float,
    plane_sep_m: float,
) -> np.ndarray:
    """Return 8 world-space corner coordinates (8, 3) of a tilted two-plane hodoscope."""
    o = np.asarray(origin, dtype=float)
    sbx, cbx = np.sin(beta_x_rad), np.cos(beta_x_rad)
    sby, cby = np.sin(beta_y_rad), np.cos(beta_y_rad)
    u_x = np.array([cbx, 0.0, -sbx])
    u_y = np.array([-sbx * sby, cby, -cbx * sby])
    n = np.array([sbx * cby, sby, cbx * cby])

    half_L = 0.5 * side_length_m
    half_H = 0.5 * plane_sep_m
    corners = []
    for sx in (-half_L, half_L):
        for sy in (-half_L, half_L):
            for sn in (-half_H, half_H):
                corners.append(o + sx * u_x + sy * u_y + sn * n)
    return np.asarray(corners, dtype=float)


class PyramidTarget:
    """Square-based pyramid with optional spherical void and exact ray-face chords.

    Retains compatibility with the baseline pyramid benchmark (base=230 m,
    height=139 m, density=2.5 g/cm^3, void=(0,0,70) m, radius=10 m) while
    providing exact analytic ray-surface chords, gradients, and optional
    explicit subterranean access gallery air subtraction.
    """

    def __init__(
        self,
        base: float = 230.0,
        height: float = 139.0,
        density: float = RHO_LIMESTONE,
        void_centre: tuple[float, float, float] = (0.0, 0.0, 70.0),
        void_radius: float = 10.0,
        has_void: bool = True,
        smooth_eps: float = 0.0,
        gallery_boxes: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]] = (),
    ):
        self.base = float(base)
        self.height = float(height)
        self.density = float(density)
        self.void_centre = np.asarray(void_centre, dtype=float)
        self.void_radius = float(void_radius)
        self.has_void = bool(has_void)
        self.smooth_eps = float(smooth_eps)
        self.gallery_boxes = tuple(
            (np.asarray(bmin, dtype=float), np.asarray(bmax, dtype=float)) for bmin, bmax in gallery_boxes
        )

        h = 0.5 * self.base
        slope = h / self.height
        self._normals = np.array(
            [
                [1.0, 0.0, slope],
                [-1.0, 0.0, slope],
                [0.0, 1.0, slope],
                [0.0, -1.0, slope],
                [0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        self._offsets = np.array([h, h, h, h, 0.0, self.height], dtype=float)

    def surface_height(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
        """Return pyramid surface height h(x, y) in metres (0 outside footprint)."""
        xa = np.asarray(x, dtype=float)
        ya = np.asarray(y, dtype=float)
        half = 0.5 * self.base
        m = np.maximum(np.abs(xa), np.abs(ya))
        h = np.maximum(self.height * (1.0 - m / half), 0.0)
        return float(h.reshape(())) if (np.ndim(x) == 0 and np.ndim(y) == 0) else h

    def height_and_grad(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return surface height and subgradient (0 outside base)."""
        xa = np.asarray(x, dtype=float)
        ya = np.asarray(y, dtype=float)
        h = self.surface_height(xa, ya)
        half = 0.5 * self.base
        inside = h > 0.0
        slope = self.height / half
        x_dom = np.abs(xa) >= np.abs(ya)
        hx = np.where(inside & x_dom, -slope * np.sign(xa), 0.0)
        hy = np.where(inside & (~x_dom), -slope * np.sign(ya), 0.0)
        return h, hx, hy

    def check_station_clearance(
        self,
        origin: np.ndarray,
        beta_x_rad: float = 0.0,
        beta_y_rad: float = 0.0,
        side_length_m: float = 0.50,
        plane_sep_m: float = 0.50,
    ) -> dict[str, float | bool]:
        """Check whether all 8 detector corners sit in open air or inside an access gallery."""
        corners = detector_frame_corners(origin, beta_x_rad, beta_y_rad, side_length_m, plane_sep_m)
        surf = np.asarray(self.surface_height(corners[:, 0], corners[:, 1]), dtype=float)
        in_air = corners[:, 2] >= surf
        in_gallery = np.zeros(len(corners), dtype=bool)
        for bmin, bmax in self.gallery_boxes:
            inside_b = np.all((corners >= bmin[None, :]) & (corners <= bmax[None, :]), axis=1)
            in_gallery |= inside_b
        clear = bool(np.all(in_air | in_gallery))
        min_margin = float(np.min(corners[:, 2] - surf))
        return {
            "is_clear": clear,
            "origin_surface_m": float(self.surface_height(float(origin[0]), float(origin[1]))),
            "origin_clearance_m": float(origin[2] - self.surface_height(float(origin[0]), float(origin[1]))),
            "min_corner_surface_clearance_m": min_margin,
            "in_gallery": bool(np.all(in_gallery)) if self.gallery_boxes else False,
        }

    def without_void(self) -> "PyramidTarget":
        return PyramidTarget(
            base=self.base,
            height=self.height,
            density=self.density,
            void_centre=tuple(self.void_centre),
            void_radius=self.void_radius,
            has_void=False,
            smooth_eps=self.smooth_eps,
            gallery_boxes=self.gallery_boxes,
        )

    def density_at(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Pointwise density (g/cm^3) for validation against legacy ray marching."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        z = np.asarray(z, dtype=float)
        half = 0.5 * self.base
        half_at_z = half * (1.0 - np.clip(z, 0.0, self.height) / self.height)
        inside = (z >= 0.0) & (z <= self.height) & (np.abs(x) <= half_at_z) & (np.abs(y) <= half_at_z)
        rho = np.where(inside, self.density, RHO_AIR)
        for bmin, bmax in self.gallery_boxes:
            in_g = (
                (x >= bmin[0]) & (x <= bmax[0])
                & (y >= bmin[1]) & (y <= bmax[1])
                & (z >= bmin[2]) & (z <= bmax[2])
            )
            rho = np.where(in_g, RHO_AIR, rho)
        if self.has_void:
            cx, cy, cz = self.void_centre
            r2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
            rho = np.where(r2 <= self.void_radius ** 2, RHO_AIR, rho)
        return rho

    def _pyramid_chord_and_grads(
        self, origin: np.ndarray, directions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact analytic ray-pyramid entry/exit parameters and gradients."""
        o = np.asarray(origin, dtype=float)
        d = np.asarray(directions, dtype=float)
        flat_d = d.reshape(-1, 3)
        n_rays = flat_d.shape[0]

        numer = self._offsets - self._normals @ o
        denom = flat_d @ self._normals.T

        t_enter = np.zeros(n_rays, dtype=float)
        d_ten_do = np.zeros((n_rays, 3), dtype=float)
        d_ten_dd = np.zeros((n_rays, 3), dtype=float)

        t_exit = np.full(n_rays, 1.0e9, dtype=float)
        d_tex_do = np.zeros((n_rays, 3), dtype=float)
        d_tex_dd = np.zeros((n_rays, 3), dtype=float)

        for k in range(6):
            ak = self._normals[k]
            den = denom[:, k]
            num = numer[k]
            is_upper = den > 1.0e-12
            is_lower = den < -1.0e-12
            is_para_out = (~is_upper) & (~is_lower) & (num < 0.0)

            safe_den = np.where(np.abs(den) > 1.0e-12, den, 1.0)
            t_k = np.where(np.abs(den) > 1.0e-12, num / safe_den, 0.0)
            dt_do = -ak[None, :] / safe_den[:, None]
            dt_dd = -(num / np.where(np.abs(den) > 1.0e-12, den ** 2, 1.0))[:, None] * ak[None, :]

            upd_lo = is_lower & (t_k > t_enter)
            t_enter = np.where(upd_lo, t_k, t_enter)
            d_ten_do = np.where(upd_lo[:, None], dt_do, d_ten_do)
            d_ten_dd = np.where(upd_lo[:, None], dt_dd, d_ten_dd)

            upd_hi = is_upper & (t_k < t_exit)
            t_exit = np.where(upd_hi, t_k, t_exit)
            d_tex_do = np.where(upd_hi[:, None], dt_do, d_tex_do)
            d_tex_dd = np.where(upd_hi[:, None], dt_dd, d_tex_dd)

            t_exit = np.where(is_para_out, -1.0, t_exit)

        hit = t_exit > t_enter
        chord = np.where(hit, t_exit - t_enter, 0.0)
        dL_do = np.where(hit[:, None], d_tex_do - d_ten_do, 0.0)
        dL_dd = np.where(hit[:, None], d_tex_dd - d_ten_dd, 0.0)

        shape = d.shape[:-1]
        return (
            chord.reshape(shape),
            dL_do.reshape(shape + (3,)),
            dL_dd.reshape(shape + (3,)),
            t_enter.reshape(shape),
            np.where(hit, t_exit, t_enter).reshape(shape),
        )

    def opacity_and_grads(
        self,
        origin: np.ndarray,
        directions: np.ndarray,
        include_void: bool = True,
        ambient_air_length: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Compute exact column opacity (g/cm^2) and analytic gradients wrt origin & direction."""
        d = np.asarray(directions, dtype=float)
        flat_d = d.reshape(-1, 3)
        L_pyr, dpyr_do, dpyr_dd, t_en, t_ex = self._pyramid_chord_and_grads(origin, flat_d)

        # Subtract explicit access gallery air paths if defined
        L_gal = np.zeros_like(L_pyr)
        for bmin, bmax in self.gallery_boxes:
            gt0, gt1 = ray_aabb_intervals(origin, flat_d, bmin, bmax)
            c0 = np.maximum(gt0, t_en)
            c1 = np.minimum(gt1, t_ex)
            L_gal += np.maximum(c1 - c0, 0.0)
        L_pyr_eff = np.maximum(L_pyr - L_gal, 0.0)

        if self.has_void and include_void:
            L_void, dvoid_do, dvoid_dd = ray_sphere_chord_and_grads(
                origin, flat_d, self.void_centre, self.void_radius, smooth_eps=self.smooth_eps
            )
            L_void = np.minimum(L_void, L_pyr_eff)
        else:
            L_void = np.zeros_like(L_pyr_eff)
            dvoid_do = np.zeros_like(dpyr_do)
            dvoid_dd = np.zeros_like(dpyr_dd)

        L_rock = np.maximum(L_pyr_eff - L_void, 0.0)
        delta_rho = self.density - RHO_AIR
        opacity = (
            L_rock * self.density * 100.0
            + (L_void + L_gal) * RHO_AIR * 100.0
            + np.maximum(ambient_air_length - L_pyr, 0.0) * RHO_AIR * 100.0
        )
        if ambient_air_length <= 0.0:
            dop_do = (dpyr_do * self.density - dvoid_do * delta_rho) * 100.0
            dop_dd = (dpyr_dd * self.density - dvoid_dd * delta_rho) * 100.0
        else:
            dop_do = ((dpyr_do * (self.density - RHO_AIR)) - dvoid_do * delta_rho) * 100.0
            dop_dd = ((dpyr_dd * (self.density - RHO_AIR)) - dvoid_dd * delta_rho) * 100.0

        shape = d.shape[:-1]
        return {
            "opacity": opacity.reshape(shape),
            "d_op_d_origin": dop_do.reshape(shape + (3,)),
            "d_op_d_dir": dop_dd.reshape(shape + (3,)),
            "rock_chord_m": L_rock.reshape(shape),
            "void_chord_m": L_void.reshape(shape),
            "t_enter_m": t_en.reshape(shape),
            "t_exit_m": t_ex.reshape(shape),
        }

    def opacity(self, origin: np.ndarray, directions: np.ndarray, include_void: bool = True) -> np.ndarray:
        return self.opacity_and_grads(origin, directions, include_void=include_void)["opacity"]


class KarstMassifTarget:
    """Smooth C^2 bicubic terrain heightfield target for karst massifs and tunnels.

    Supports differentiable ray-surface root-finding via Newton-Raphson with
    implicit-function-theorem gradients, optional sloping weathered/soil layers,
    explicit access-tunnel air subtraction, non-overlapping multi-void evaluation,
    and tilted-detector ground-clearance verification.
    """

    def __init__(
        self,
        x_grid: np.ndarray,
        y_grid: np.ndarray,
        elev_m: np.ndarray,
        density: float = RHO_LIMESTONE,
        void_centre: tuple[float, float, float] = (0.0, -14.0, 56.0),
        void_radius: float = 8.0,
        has_void: bool = True,
        smooth_eps: float = 0.25,
        epikarst_thickness_m: float = 0.0,
        epikarst_density: float = RHO_LIMESTONE,
        epikarst_slope_xy: tuple[float, float] = (0.0, 0.0),
        extra_voids: Sequence[tuple[float, float, float, float]] = (),
        tunnel_boxes: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]] = (),
        _precomputed_spline: RectBivariateSpline | None = None,
    ):
        self.x_grid = np.asarray(x_grid, dtype=float)
        self.y_grid = np.asarray(y_grid, dtype=float)
        self.elev_m = np.asarray(elev_m, dtype=float)
        self.density = float(density)
        self.void_centre = np.asarray(void_centre, dtype=float)
        self.void_radius = float(void_radius)
        self.has_void = bool(has_void)
        self.smooth_eps = float(smooth_eps)
        self.epikarst_thickness_m = float(epikarst_thickness_m)
        self.epikarst_density = float(epikarst_density)
        self.epikarst_slope_xy = (float(epikarst_slope_xy[0]), float(epikarst_slope_xy[1]))
        self.extra_voids = tuple(tuple(map(float, v)) for v in extra_voids)
        self.tunnel_boxes = tuple(
            (np.asarray(bmin, dtype=float), np.asarray(bmax, dtype=float)) for bmin, bmax in tunnel_boxes
        )
        self._spline = (
            _precomputed_spline
            if _precomputed_spline is not None
            else RectBivariateSpline(self.x_grid, self.y_grid, self.elev_m, kx=3, ky=3)
        )

    def surface_height(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray | float:
        """Evaluate smooth ground elevation h(x, y) in metres."""
        xa = np.clip(np.asarray(x, dtype=float), self.x_grid[0], self.x_grid[-1])
        ya = np.clip(np.asarray(y, dtype=float), self.y_grid[0], self.y_grid[-1])
        h = self._spline.ev(xa, ya)
        return float(np.asarray(h).reshape(())) if (np.ndim(x) == 0 and np.ndim(y) == 0) else np.asarray(h, dtype=float)

    def height_and_grad(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate bicubic height h(x, y) and partial derivatives dh/dx, dh/dy."""
        x_c = np.clip(x, self.x_grid[0], self.x_grid[-1])
        y_c = np.clip(y, self.y_grid[0], self.y_grid[-1])
        h = self._spline.ev(x_c, y_c)
        hx = self._spline.ev(x_c, y_c, dx=1, dy=0)
        hy = self._spline.ev(x_c, y_c, dx=0, dy=1)
        return h, hx, hy

    def check_station_clearance(
        self,
        origin: np.ndarray,
        beta_x_rad: float = 0.0,
        beta_y_rad: float = 0.0,
        side_length_m: float = 0.50,
        plane_sep_m: float = 0.50,
    ) -> dict[str, float | bool]:
        """Check that all 8 corners of a tilted hodoscope clear terrain or sit inside a tunnel."""
        corners = detector_frame_corners(origin, beta_x_rad, beta_y_rad, side_length_m, plane_sep_m)
        surf = np.asarray(self.surface_height(corners[:, 0], corners[:, 1]), dtype=float)
        in_air = corners[:, 2] >= surf
        in_tunnel = np.zeros(len(corners), dtype=bool)
        for bmin, bmax in self.tunnel_boxes:
            inside_b = np.all((corners >= bmin[None, :]) & (corners <= bmax[None, :]), axis=1)
            in_tunnel |= inside_b
        clear = bool(np.all(in_air | in_tunnel))
        orig_h = float(self.surface_height(float(origin[0]), float(origin[1])))
        return {
            "is_clear": clear,
            "origin_surface_m": orig_h,
            "origin_clearance_m": float(origin[2] - orig_h),
            "min_corner_surface_clearance_m": float(np.min(corners[:, 2] - surf)),
            "in_tunnel": bool(np.all(in_tunnel)) if self.tunnel_boxes else False,
        }

    def without_void(self) -> "KarstMassifTarget":
        return KarstMassifTarget(
            self.x_grid,
            self.y_grid,
            self.elev_m,
            density=self.density,
            void_centre=tuple(self.void_centre),
            void_radius=self.void_radius,
            has_void=False,
            smooth_eps=self.smooth_eps,
            epikarst_thickness_m=self.epikarst_thickness_m,
            epikarst_density=self.epikarst_density,
            epikarst_slope_xy=self.epikarst_slope_xy,
            extra_voids=(),
            tunnel_boxes=self.tunnel_boxes,
            _precomputed_spline=self._spline,
        )

    def _trace_exit_surface(
        self,
        origin: np.ndarray,
        flat_d: np.ndarray,
        height_offset: float = 0.0,
        slope_xy: tuple[float, float] = (0.0, 0.0),
        t_max: float = 420.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Find ray entry/exit through terrain surface z = h(x,y) - height_offset - sx*x - sy*y
        and return (chord_m, dchord_do, dchord_dd, t_enter, t_exit) fully vectorized.
        """
        o = np.asarray(origin, dtype=float)
        n_rays = flat_d.shape[0]
        sx, sy = slope_xy
        t_scan = np.linspace(0.0, t_max, 96)
        xs = o[0] + t_scan[None, :] * flat_d[:, 0:1]
        ys = o[1] + t_scan[None, :] * flat_d[:, 1:2]
        zs = o[2] + t_scan[None, :] * flat_d[:, 2:3]
        hs = (
            self._spline.ev(
                np.clip(xs, self.x_grid[0], self.x_grid[-1]).ravel(),
                np.clip(ys, self.y_grid[0], self.y_grid[-1]).ravel(),
            ).reshape(xs.shape)
            - np.maximum(height_offset + sx * xs + sy * ys, 0.0)
        )

        inside = (zs <= hs) & (zs >= 0.0)
        has_hit = np.any(inside, axis=1)

        t_enter = np.zeros(n_rays, dtype=float)
        t_exit = np.zeros(n_rays, dtype=float)
        dten_do = np.zeros((n_rays, 3), dtype=float)
        dten_dd = np.zeros((n_rays, 3), dtype=float)
        dtex_do = np.zeros((n_rays, 3), dtype=float)
        dtex_dd = np.zeros((n_rays, 3), dtype=float)

        if not np.any(has_hit):
            return np.zeros(n_rays), dtex_do, dtex_dd, t_enter, t_exit

        idx_hits = np.flatnonzero(has_hit)
        inside_h = inside[idx_hits]
        i_first = np.argmax(inside_h, axis=1)
        i_last = inside_h.shape[1] - 1 - np.argmax(inside_h[:, ::-1], axis=1)
        dh = flat_d[idx_hits]

        need_entry = (i_first > 0) & (zs[idx_hits, 0] > hs[idx_hits, 0])
        if np.any(need_entry):
            e_idx = np.flatnonzero(need_entry)
            t_a = t_scan[i_first[e_idx] - 1]
            t_b = t_scan[i_first[e_idx]]
            t_en = 0.5 * (t_a + t_b)
            de = dh[e_idx]
            for _ in range(8):
                px = o[0] + t_en * de[:, 0]
                py = o[1] + t_en * de[:, 1]
                pz = o[2] + t_en * de[:, 2]
                hv, hx, hy = self.height_and_grad(px, py)
                off_val = np.maximum(height_offset + sx * px + sy * py, 0.0)
                active_off = (height_offset + sx * px + sy * py) > 0.0
                hx_eff = hx - np.where(active_off, sx, 0.0)
                hy_eff = hy - np.where(active_off, sy, 0.0)
                f_val = pz - (hv - off_val)
                df_dt = de[:, 2] - hx_eff * de[:, 0] - hy_eff * de[:, 1]
                safe = np.abs(df_dt) > 1.0e-9
                step = np.where(safe, f_val / np.where(safe, df_dt, 1.0), 0.0)
                t_en = np.clip(t_en - step, t_a - 2.0, t_b + 2.0)

            t_en = np.maximum(t_en, 0.0)
            px = o[0] + t_en * de[:, 0]
            py = o[1] + t_en * de[:, 1]
            _, hx, hy = self.height_and_grad(px, py)
            active_off = (height_offset + sx * px + sy * py) > 0.0
            hx_eff = hx - np.where(active_off, sx, 0.0)
            hy_eff = hy - np.where(active_off, sy, 0.0)
            grad_s = np.column_stack([-hx_eff, -hy_eff, np.ones_like(hx)])
            df_dt = np.sum(grad_s * de, axis=1)
            safe = np.abs(df_dt) > 1.0e-8
            inv_df = np.where(safe, 1.0 / np.where(safe, df_dt, 1.0), 0.0)

            global_e = idx_hits[e_idx]
            t_enter[global_e] = t_en
            dten_do[global_e] = -grad_s * inv_df[:, None]
            dten_dd[global_e] = -(t_en * inv_df)[:, None] * grad_s

        need_exit = i_last < (len(t_scan) - 1)
        if np.any(need_exit):
            x_idx = np.flatnonzero(need_exit)
            t_a = t_scan[i_last[x_idx]]
            t_b = t_scan[i_last[x_idx] + 1]
            t_ex = 0.5 * (t_a + t_b)
            dx_dir = dh[x_idx]
            for _ in range(8):
                px = o[0] + t_ex * dx_dir[:, 0]
                py = o[1] + t_ex * dx_dir[:, 1]
                pz = o[2] + t_ex * dx_dir[:, 2]
                hv, hx, hy = self.height_and_grad(px, py)
                off_val = np.maximum(height_offset + sx * px + sy * py, 0.0)
                active_off = (height_offset + sx * px + sy * py) > 0.0
                hx_eff = hx - np.where(active_off, sx, 0.0)
                hy_eff = hy - np.where(active_off, sy, 0.0)
                f_val = pz - (hv - off_val)
                df_dt = dx_dir[:, 2] - hx_eff * dx_dir[:, 0] - hy_eff * dx_dir[:, 1]
                safe = np.abs(df_dt) > 1.0e-9
                step = np.where(safe, f_val / np.where(safe, df_dt, 1.0), 0.0)
                t_ex = np.clip(t_ex - step, t_a - 2.0, t_b + 2.0)

            global_x = idx_hits[x_idx]
            t_ex = np.maximum(t_ex, t_enter[global_x])
            px = o[0] + t_ex * dx_dir[:, 0]
            py = o[1] + t_ex * dx_dir[:, 1]
            _, hx, hy = self.height_and_grad(px, py)
            active_off = (height_offset + sx * px + sy * py) > 0.0
            hx_eff = hx - np.where(active_off, sx, 0.0)
            hy_eff = hy - np.where(active_off, sy, 0.0)
            grad_s = np.column_stack([-hx_eff, -hy_eff, np.ones_like(hx)])
            df_dt = np.sum(grad_s * dx_dir, axis=1)
            safe = np.abs(df_dt) > 1.0e-8
            inv_df = np.where(safe, 1.0 / np.where(safe, df_dt, 1.0), 0.0)

            t_exit[global_x] = t_ex
            dtex_do[global_x] = -grad_s * inv_df[:, None]
            dtex_dd[global_x] = -(t_ex * inv_df)[:, None] * grad_s

        chord = np.maximum(t_exit - t_enter, 0.0)
        return chord, dtex_do - dten_do, dtex_dd - dten_dd, t_enter, t_exit

    def opacity_and_grads(
        self,
        origin: np.ndarray,
        directions: np.ndarray,
        include_void: bool = True,
    ) -> dict[str, np.ndarray]:
        """Compute column opacity (g/cm^2) and analytic implicit-function gradients."""
        d = np.asarray(directions, dtype=float)
        flat_d = d.reshape(-1, 3)

        L_total, dtot_do, dtot_dd, t_en, t_ex = self._trace_exit_surface(origin, flat_d, 0.0)

        # Subtract explicit access-tunnel air chords if tunnel boxes are specified
        L_tun = np.zeros_like(L_total)
        for bmin, bmax in self.tunnel_boxes:
            gt0, gt1 = ray_aabb_intervals(origin, flat_d, bmin, bmax)
            c0 = np.maximum(gt0, t_en)
            c1 = np.minimum(gt1, t_ex)
            L_tun += np.maximum(c1 - c0, 0.0)
        L_total_eff = np.maximum(L_total - L_tun, 0.0)

        if self.epikarst_thickness_m > 0.0 and abs(self.epikarst_density - self.density) > 1.0e-9:
            L_core, dcore_do, dcore_dd, _, _ = self._trace_exit_surface(
                origin,
                flat_d,
                height_offset=self.epikarst_thickness_m,
                slope_xy=self.epikarst_slope_xy,
            )
            L_core = np.minimum(np.maximum(L_core - L_tun, 0.0), L_total_eff)
            L_epi = L_total_eff - L_core
            op_rock = (L_core * self.density + L_epi * self.epikarst_density) * 100.0
            dop_do = (dcore_do * self.density + (dtot_do - dcore_do) * self.epikarst_density) * 100.0
            dop_dd = (dcore_dd * self.density + (dtot_dd - dcore_dd) * self.epikarst_density) * 100.0
        else:
            op_rock = L_total_eff * self.density * 100.0
            dop_do = dtot_do * self.density * 100.0
            dop_dd = dtot_dd * self.density * 100.0

        if include_void and (self.has_void or self.extra_voids):
            if self.extra_voids:
                # Exact non-overlapping 1D union across all simultaneous cavities
                void_list = list(self.extra_voids)
                if self.has_void:
                    void_list.insert(
                        0,
                        (
                            float(self.void_centre[0]),
                            float(self.void_centre[1]),
                            float(self.void_centre[2]),
                            float(self.void_radius),
                        ),
                    )
                L_void = union_void_chord_length(origin, flat_d, t_en, t_ex, void_list)
                L_void = np.minimum(L_void, L_total_eff)
                dvoid_do = np.zeros_like(dop_do)
                dvoid_dd = np.zeros_like(dop_dd)
            else:
                L_void, dvoid_do, dvoid_dd = ray_sphere_chord_and_grads(
                    origin, flat_d, self.void_centre, self.void_radius, smooth_eps=self.smooth_eps
                )
                L_void = np.minimum(L_void, L_total_eff)
        else:
            L_void = np.zeros_like(L_total_eff)
            dvoid_do = np.zeros_like(dop_do)
            dvoid_dd = np.zeros_like(dop_dd)

        delta_rho = self.density - RHO_AIR
        opacity = np.maximum(op_rock - L_void * delta_rho * 100.0, 0.0)
        dop_do = dop_do - dvoid_do * delta_rho * 100.0
        dop_dd = dop_dd - dvoid_dd * delta_rho * 100.0

        shape = d.shape[:-1]
        return {
            "opacity": opacity.reshape(shape),
            "d_op_d_origin": dop_do.reshape(shape + (3,)),
            "d_op_d_dir": dop_dd.reshape(shape + (3,)),
            "rock_chord_m": np.maximum(L_total_eff - L_void, 0.0).reshape(shape),
            "void_chord_m": L_void.reshape(shape),
            "t_enter_m": t_en.reshape(shape),
            "t_exit_m": t_ex.reshape(shape),
        }

    def opacity(self, origin: np.ndarray, directions: np.ndarray, include_void: bool = True) -> np.ndarray:
        return self.opacity_and_grads(origin, directions, include_void=include_void)["opacity"]


def make_batu_caves_proxy_target(
    density: float = RHO_LIMESTONE,
    void_centre: tuple[float, float, float] = (0.0, -14.0, 56.0),
    void_radius: float = 8.0,
    has_void: bool = True,
    smooth_eps: float = 0.25,
    epikarst_thickness_m: float = 0.0,
    epikarst_density: float = RHO_LIMESTONE,
    epikarst_slope_xy: tuple[float, float] = (0.0, 0.0),
    extra_voids: Sequence[tuple[float, float, float, float]] = (),
    vertical_perturbation_m: float = 0.0,
) -> KarstMassifTarget:
    """Construct a steep-flanked C^2 tropical tower-karst proxy elevation model.

    Models steep ~65-75 deg limestone mogote cliffs rising to ~118 m over a compact
    ~160 m x 125 m elongated tower aligned with the N57W fracture strike, dropping
    cleanly onto a flat accessible alluvial valley floor (h <= 1.5 m) outside
    |y| >= 100 m and |x| >= 105 m so exterior cliff-toe detector pads sit strictly
    above ground with unobstructed upward sightlines through the massif.
    """
    x_grid = np.linspace(-220.0, 220.0, 111)
    y_grid = np.linspace(-200.0, 200.0, 101)
    X, Y = np.meshgrid(x_grid, y_grid, indexing="ij")

    phi = np.radians(33.0)
    u = X * np.cos(phi) + Y * np.sin(phi)
    v = -X * np.sin(phi) + Y * np.cos(phi)

    # Steep super-Gaussian tower karst dropping cleanly to flat valley floor around cliff toe
    r_ell = np.sqrt((u / 78.0) ** 2 + (v / 60.0) ** 2 + 1.0e-4)
    main_tower = 118.0 * np.exp(-(r_ell ** 4.2))
    east_pinnacle = 34.0 * np.exp(-(((X - 30.0) / 30.0) ** 2 + ((Y - 12.0) / 26.0) ** 2) ** 2.2)
    west_shoulder = 26.0 * np.exp(-(((X + 32.0) / 30.0) ** 2 + ((Y + 10.0) / 26.0) ** 2) ** 2.2)
    rough = 3.5 * np.sin(0.07 * u) * np.cos(0.08 * v) * np.exp(-0.8 * r_ell ** 2)

    elev = np.maximum(main_tower + east_pinnacle + west_shoulder + rough + vertical_perturbation_m, 0.0)
    return KarstMassifTarget(
        x_grid=x_grid,
        y_grid=y_grid,
        elev_m=elev,
        density=density,
        void_centre=void_centre,
        void_radius=void_radius,
        has_void=has_void,
        smooth_eps=smooth_eps,
        epikarst_thickness_m=epikarst_thickness_m,
        epikarst_density=epikarst_density,
        epikarst_slope_xy=epikarst_slope_xy,
        extra_voids=extra_voids,
    )


def make_tunnel_survey_target(
    density: float = RHO_LIMESTONE,
    void_centre: tuple[float, float, float] = (0.0, 12.0, 52.0),
    void_radius: float = 8.0,
    has_void: bool = True,
    smooth_eps: float = 0.25,
    epikarst_thickness_m: float = 0.0,
    epikarst_density: float = RHO_LIMESTONE,
    epikarst_slope_xy: tuple[float, float] = (0.0, 0.0),
    extra_voids: Sequence[tuple[float, float, float, float]] = (),
) -> KarstMassifTarget:
    """Construct an accessible underground tunnel benchmark beneath a 105 m limestone hill.

    Models an east-west access tunnel running along y in [-2.0, 2.0] m, x in [-70, 70] m,
    z in [0.0, 3.5] m (3.5 m ceiling height, air path explicitly subtracted from rock
    overburden) beneath an asymmetric limestone ridge, matching real tunnel-based
    cavity-search campaigns (e.g. Mt. Echia, Temperino Mine, Alfreton Old Tunnel).
    """
    x_grid = np.linspace(-180.0, 180.0, 91)
    y_grid = np.linspace(-180.0, 180.0, 91)
    X, Y = np.meshgrid(x_grid, y_grid, indexing="ij")

    r_hill = np.sqrt(((X - 8.0) / 105.0) ** 2 + ((Y - 10.0) / 88.0) ** 2 + 1.0e-4)
    hill = 104.0 * np.exp(-(r_hill ** 2.6)) + 14.0 * np.exp(-(((X + 35.0) / 48.0) ** 2 + ((Y - 25.0) / 42.0) ** 2))
    elev = np.maximum(hill, 0.0)

    # Explicit 4 m wide x 3.5 m high surveyed tunnel along x in [-70, 70] m at y = 0
    tunnel_box = ((-70.0, -2.0, 0.0), (70.0, 2.0, 3.5))
    return KarstMassifTarget(
        x_grid=x_grid,
        y_grid=y_grid,
        elev_m=elev,
        density=density,
        void_centre=void_centre,
        void_radius=void_radius,
        has_void=has_void,
        smooth_eps=smooth_eps,
        epikarst_thickness_m=epikarst_thickness_m,
        epikarst_density=epikarst_density,
        epikarst_slope_xy=epikarst_slope_xy,
        extra_voids=extra_voids,
        tunnel_boxes=(tunnel_box,),
    )
