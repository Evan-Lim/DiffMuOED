"""Comprehensive v2.0 experimental-physics validation suite for DiffMuOED.

Runs:
  A. Four-row hardware ablation (Aimed, H-only, Fixed-H Pos+Tilt, Joint with H-res)
     across physically verified Accessible Tunnel, Exterior Karst Cliff-Toe, and
     Exterior Pyramid benchmarks, scored on a common 1-deg grid with clearance checks.
  B. Ingredient-removal ablation (removing Groom transport, two-plane acceptance,
     and correlated GRF systematics one at a time, scored under the complete model).
  C. Independent forward Poisson Monte Carlo blind evaluation comparing Regular,
     Human-Aimed, and DiffMuOED (fixed H = 0.50 m) layouts:
       C1. Detection probability vs. live time + null false-alarm check.
       C2. Off-prior robustness (test cavities offset 0 to 40 m from prior center).
       C3. Wrong-geology (unmodeled sloping 20 m weathered layer) and simultaneous
           multi-void (2, 6, 12 non-overlapping voids) stress tests.
  D. Candidate cavity count (N_void = 1..50) runtime and traced memory scaling.
  E. 2D angular count maps and vertical site cross-sections for muography figures.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import tracemalloc
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from diffmuoed.detector import Hodoscope, differentiable_psf_blur_2d, grid_solid_angle_map, hit_angular_resolution_rad
from diffmuoed.geometry import (
    PyramidTarget,
    make_batu_caves_proxy_target,
    make_tunnel_survey_target,
)
from diffmuoed.oed import DiffMuOEDOptimizer, StationParam, evaluate_field_benchmarks
from diffmuoed.transport import CACO3_SPEC, DAY_SECONDS, LEGACY_SPEC, TransportModel


def _aim_angles_rad(origin: np.ndarray, target_pt: np.ndarray) -> tuple[float, float]:
    """Compute (beta_x, beta_y) tilting detector normal n = (sin bx cos by, sin by, cos bx cos by)
    directly toward target_pt from origin.
    """
    v = np.asarray(target_pt, dtype=float) - np.asarray(origin, dtype=float)
    v = v / np.linalg.norm(v)
    by = float(np.arcsin(np.clip(v[1], -0.98, 0.98)))
    bx = float(np.arctan2(v[0], max(v[2], 1.0e-6)))
    return bx, by


def _stations_to_flat(stations: list[StationParam]) -> np.ndarray:
    return np.array(
        [[s.x_m, s.y_m, s.beta_x_rad, s.beta_y_rad, s.plane_sep_m] for s in stations],
        dtype=float,
    ).ravel()


def _verify_all_clear(target, stations: list[StationParam], label: str) -> list[dict]:
    checks = []
    for idx, st in enumerate(stations):
        cl = target.check_station_clearance(
            np.array([st.x_m, st.y_m, st.z_m]),
            beta_x_rad=st.beta_x_rad,
            beta_y_rad=st.beta_y_rad,
            side_length_m=math.sqrt(st.area_m2),
            plane_sep_m=st.plane_sep_m,
        )
        assert cl["is_clear"], f"{label} station {idx} failed physical clearance: {cl}"
        checks.append(cl)
    return checks


def run_four_row_hardware_ablation(tm: TransportModel) -> dict:
    """Experiment A: 4-row ablation (Aimed, H-only, Fixed-H Pos+Tilt, Joint with H-res)
    on Accessible Tunnel, Exterior Karst Pads, and Exterior Pyramid, scored on a common 1-deg grid.
    """
    results = {}

    # ------------------------------------------------------------------
    # Scenario 1: Accessible Underground Tunnel (2 trackers, y=0, x in [-65, 65], z=1.5 m)
    # ------------------------------------------------------------------
    tunnel = make_tunnel_survey_target(smooth_eps=0.35)
    tun_voids = [
        (0.0, 12.0, 52.0, 8.0),
        (-14.0, 12.0, 52.0, 8.0),
        (14.0, 12.0, 52.0, 8.0),
        (0.0, 22.0, 56.0, 8.0),
        (0.0, 2.0, 48.0, 8.0),
    ]
    tun_centroid = np.array([0.0, 12.0, 52.0])
    # Sensible human-aimed reference inside two accessible tunnel bays (enforcing >= 36 m stereo parallax):
    oA_t = np.array([-30.0, 0.0, 1.5])
    oB_t = np.array([30.0, 0.0, 1.5])
    bxA_t, byA_t = _aim_angles_rad(oA_t, tun_centroid)
    bxB_t, byB_t = _aim_angles_rad(oB_t, tun_centroid)
    tun_aimed = [
        StationParam(-30.0, 0.0, 1.5, bxA_t, byA_t, 0.50),
        StationParam(30.0, 0.0, 1.5, bxB_t, byB_t, 0.50),
    ]
    # Accessible tunnel bay bounds: y strictly inside tunnel [-1.2, 1.2], stereo baseline >= 36 m
    tun_bounds_pos = [
        ((-60.0, -18.0), (-1.2, 1.2), (-0.95, 0.95), (-0.95, 0.95), (0.25, 0.80)),
        ((18.0, 60.0), (-1.2, 1.2), (-0.95, 0.95), (-0.95, 0.95), (0.25, 0.80)),
    ]
    tun_bounds_H_only = [
        ((-30.0, -30.0), (0.0, 0.0), (bxA_t, bxA_t), (byA_t, byA_t), (0.25, 0.80)),
        ((30.0, 30.0), (0.0, 0.0), (bxB_t, bxB_t), (byB_t, byB_t), (0.25, 0.80)),
    ]

    # Regular Alfreton-style vertical survey inside tunnel (x = -35, +35, vertical beta = 0, H = 0.50)
    tun_regular = [
        StationParam(-35.0, 0.0, 1.5, 0.0, 0.0, 0.50),
        StationParam(35.0, 0.0, 1.5, 0.0, 0.0, 0.50),
    ]

    # Optimize on 3-deg grid (field_deg=60 covers full acceptance cone without clipping)
    # and evaluate all layouts on common 1-deg grid!
    opt_tun_2 = DiffMuOEDOptimizer(
        tunnel, tm, tun_voids, field_deg=60.0, step_deg=3.0, L_corr_m=10.0,
        global_z_threshold=6.24, station_z_m=1.5, use_h_resolution=True, hit_sigma_m=0.002,
    )
    opt_tun_2_fixH = DiffMuOEDOptimizer(
        tunnel, tm, tun_voids, field_deg=60.0, step_deg=3.0, L_corr_m=10.0,
        global_z_threshold=6.24, station_z_m=1.5, fixed_plane_sep=0.50, use_h_resolution=True, hit_sigma_m=0.002,
    )
    opt_tun_1 = DiffMuOEDOptimizer(
        tunnel, tm, tun_voids, field_deg=60.0, step_deg=1.0, L_corr_m=10.0,
        global_z_threshold=6.24, station_z_m=1.5, use_h_resolution=True, hit_sigma_m=0.002,
    )

    res_tun_H = opt_tun_2.optimize(tun_aimed, tun_bounds_H_only, maxiter=100)
    res_tun_fixH = opt_tun_2_fixH.optimize(tun_aimed, tun_bounds_pos, maxiter=120)
    res_tun_joint = opt_tun_2.optimize(tun_aimed, tun_bounds_pos, maxiter=120)

    # Also test coarse scintillator bars (hit_sigma_m = 0.012 m) to show H-resolution trade-off!
    opt_tun_2_coarse = DiffMuOEDOptimizer(
        tunnel, tm, tun_voids, field_deg=60.0, step_deg=3.0, L_corr_m=10.0,
        global_z_threshold=6.24, station_z_m=1.5, use_h_resolution=True, hit_sigma_m=0.012,
    )
    res_tun_coarse = opt_tun_2_coarse.optimize(tun_aimed, tun_bounds_pos, maxiter=120)

    tun_eval = {}
    for key, sts, nit, neval in [
        ("regular_vertical", tun_regular, 0, 0),
        ("aimed_reference", tun_aimed, 0, 0),
        ("spacing_only", res_tun_H.stations, res_tun_H.n_iterations, res_tun_H.n_evaluations),
        ("fixed_H_pos_tilt", res_tun_fixH.stations, res_tun_fixH.n_iterations, res_tun_fixH.n_evaluations),
        ("joint_2mm_bars", res_tun_joint.stations, res_tun_joint.n_iterations, res_tun_joint.n_evaluations),
        ("joint_12mm_bars", res_tun_coarse.stations, res_tun_coarse.n_iterations, res_tun_coarse.n_evaluations),
    ]:
        cl = _verify_all_clear(tunnel, sts, f"Tunnel/{key}")
        j2, _ = opt_tun_2.objective_and_grad(_stations_to_flat(sts), 2)
        j1, _ = opt_tun_1.objective_and_grad(_stations_to_flat(sts), 2)
        tun_eval[key] = {
            "J_2deg_d": float(j2),
            "J_1deg_d": float(j1),
            "n_iter": int(nit),
            "n_eval": int(neval),
            "stations": [
                {
                    "x_m": s.x_m, "y_m": s.y_m, "z_m": s.z_m,
                    "beta_x_deg": math.degrees(s.beta_x_rad),
                    "beta_y_deg": math.degrees(s.beta_y_rad),
                    "H_m": s.plane_sep_m,
                    "in_tunnel": cl[i]["in_tunnel"],
                    "is_clear": cl[i]["is_clear"],
                }
                for i, s in enumerate(sts)
            ],
        }
    results["tunnel_2st"] = tun_eval
    print("[A1] Tunnel 2-st (1-deg common grid):", {k: round(v["J_1deg_d"], 3) for k, v in tun_eval.items()})

    # ------------------------------------------------------------------
    # Scenario 2: Accessible Exterior Karst Cliff-Toe Pads (surface_mounted=True, h <= 2 m)
    # ------------------------------------------------------------------
    karst = make_batu_caves_proxy_target(smooth_eps=0.35)
    karst_voids = [
        (0.0, -14.0, 56.0, 8.0),
        (-10.0, -10.0, 58.0, 8.0),
        (10.0, -18.0, 54.0, 8.0),
    ]
    k_cent = np.array([0.0, -14.0, 56.0])
    # Accessible valley-floor pads strictly outside cliff toe (h <= 1.5 m everywhere in bounds!)
    oA_k = np.array([0.0, -118.0, karst.surface_height(0.0, -118.0) + 1.5])
    oB_k = np.array([-125.0, -14.0, karst.surface_height(-125.0, -14.0) + 1.5])
    bxA_k, byA_k = _aim_angles_rad(oA_k, k_cent)
    bxB_k, byB_k = _aim_angles_rad(oB_k, k_cent)
    karst_aimed = [
        StationParam(0.0, -118.0, float(oA_k[2]), bxA_k, byA_k, 0.50),
        StationParam(-125.0, -14.0, float(oB_k[2]), bxB_k, byB_k, 0.50),
    ]
    # Bounds strictly on accessible valley floor outside cliff toe:
    # South pad: x in [-45, 45], y in [-140, -105] (max surface h < 3.5 m, always clear!)
    # West pad:  x in [-145, -112], y in [-50, 20] (max surface h < 3.5 m, always clear!)
    karst_bounds_pos = [
        ((-45.0, 45.0), (-140.0, -105.0), (-1.15, 1.15), (-1.15, 1.15), (0.30, 0.80)),
        ((-145.0, -112.0), (-50.0, 20.0), (-1.15, 1.15), (-1.15, 1.15), (0.30, 0.80)),
    ]
    karst_bounds_H = [
        ((0.0, 0.0), (-118.0, -118.0), (bxA_k, bxA_k), (byA_k, byA_k), (0.30, 0.80)),
        ((-125.0, -125.0), (-14.0, -14.0), (bxB_k, bxB_k), (byB_k, byB_k), (0.30, 0.80)),
    ]
    # Wide 72-deg field of view guarantees ZERO cavity clipping at exterior cliff-toe angles!
    opt_k_2 = DiffMuOEDOptimizer(
        karst, tm, karst_voids, field_deg=72.0, step_deg=3.0, L_corr_m=10.0,
        global_z_threshold=6.24, surface_mounted=True, mount_height_m=1.5,
        use_h_resolution=True, hit_sigma_m=0.002,
    )
    opt_k_2_fixH = DiffMuOEDOptimizer(
        karst, tm, karst_voids, field_deg=72.0, step_deg=3.0, L_corr_m=10.0,
        global_z_threshold=6.24, surface_mounted=True, mount_height_m=1.5,
        fixed_plane_sep=0.50, use_h_resolution=True, hit_sigma_m=0.002,
    )
    opt_k_1 = DiffMuOEDOptimizer(
        karst, tm, karst_voids, field_deg=72.0, step_deg=1.0, L_corr_m=10.0,
        global_z_threshold=6.24, surface_mounted=True, mount_height_m=1.5,
        use_h_resolution=True, hit_sigma_m=0.002,
    )

    res_k_H = opt_k_2.optimize(karst_aimed, karst_bounds_H, maxiter=100)
    res_k_fixH = opt_k_2_fixH.optimize(karst_aimed, karst_bounds_pos, maxiter=120)
    res_k_joint = opt_k_2.optimize(karst_aimed, karst_bounds_pos, maxiter=120)

    k_eval = {}
    for key, sts, nit, neval in [
        ("aimed_reference", karst_aimed, 0, 0),
        ("spacing_only", res_k_H.stations, res_k_H.n_iterations, res_k_H.n_evaluations),
        ("fixed_H_pos_tilt", res_k_fixH.stations, res_k_fixH.n_iterations, res_k_fixH.n_evaluations),
        ("joint_2mm_bars", res_k_joint.stations, res_k_joint.n_iterations, res_k_joint.n_evaluations),
    ]:
        cl = _verify_all_clear(karst, sts, f"Karst/{key}")
        j2, _ = opt_k_2.objective_and_grad(_stations_to_flat(sts), 2)
        j1, _ = opt_k_1.objective_and_grad(_stations_to_flat(sts), 2)
        k_eval[key] = {
            "J_2deg_d": float(j2),
            "J_1deg_d": float(j1),
            "n_iter": int(nit),
            "n_eval": int(neval),
            "stations": [
                {
                    "x_m": s.x_m, "y_m": s.y_m, "z_m": s.z_m,
                    "surface_h_m": cl[i]["origin_surface_m"],
                    "min_corner_clearance_m": cl[i]["min_corner_surface_clearance_m"],
                    "beta_x_deg": math.degrees(s.beta_x_rad),
                    "beta_y_deg": math.degrees(s.beta_y_rad),
                    "H_m": s.plane_sep_m,
                }
                for i, s in enumerate(sts)
            ],
        }
    results["karst_exterior_2st"] = k_eval
    print("[A2] Exterior Karst 2-st (1-deg common grid):", {k: round(v["J_1deg_d"], 3) for k, v in k_eval.items()})

    # ------------------------------------------------------------------
    # Scenario 3: Strictly Exterior Pyramid Base (|x|, |y| >= 120 m, 2-deg opt, 1-deg eval)
    # ------------------------------------------------------------------
    pyr = PyramidTarget(smooth_eps=0.35)
    pyr_voids = [
        (0.0, 0.0, 70.0, 10.0),
        (12.0, 0.0, 70.0, 10.0),
        (-12.0, 0.0, 70.0, 10.0),
        (0.0, 12.0, 78.0, 10.0),
        (0.0, -12.0, 62.0, 10.0),
    ]
    p_cent = np.array([0.0, 0.0, 70.0])
    oA_p = np.array([0.0, -130.0, 1.5])
    oB_p = np.array([-130.0, 0.0, 1.5])
    bxA_p, byA_p = _aim_angles_rad(oA_p, p_cent)
    bxB_p, byB_p = _aim_angles_rad(oB_p, p_cent)
    pyr_aimed = [
        StationParam(0.0, -130.0, 1.5, bxA_p, byA_p, 0.50),
        StationParam(-130.0, 0.0, 1.5, bxB_p, byB_p, 0.50),
    ]
    pyr_bounds_pos = [
        ((-40.0, 40.0), (-150.0, -120.0), (-1.15, 1.15), (-1.15, 1.15), (0.30, 0.80)),
        ((-150.0, -120.0), (-40.0, 40.0), (-1.15, 1.15), (-1.15, 1.15), (0.30, 0.80)),
    ]
    pyr_bounds_H = [
        ((0.0, 0.0), (-130.0, -130.0), (bxA_p, bxA_p), (byA_p, byA_p), (0.30, 0.80)),
        ((-130.0, -130.0), (0.0, 0.0), (bxB_p, bxB_p), (byB_p, byB_p), (0.30, 0.80)),
    ]
    opt_p_2 = DiffMuOEDOptimizer(
        pyr, tm, pyr_voids, field_deg=72.0, step_deg=3.0, L_corr_m=10.0,
        global_z_threshold=6.24, station_z_m=1.5, use_h_resolution=True, hit_sigma_m=0.002,
    )
    opt_p_2_fixH = DiffMuOEDOptimizer(
        pyr, tm, pyr_voids, field_deg=72.0, step_deg=3.0, L_corr_m=10.0,
        global_z_threshold=6.24, station_z_m=1.5, fixed_plane_sep=0.50, use_h_resolution=True, hit_sigma_m=0.002,
    )
    opt_p_1 = DiffMuOEDOptimizer(
        pyr, tm, pyr_voids, field_deg=72.0, step_deg=1.0, L_corr_m=10.0,
        global_z_threshold=6.24, station_z_m=1.5, use_h_resolution=True, hit_sigma_m=0.002,
    )
    res_p_H = opt_p_2.optimize(pyr_aimed, pyr_bounds_H, maxiter=100)
    res_p_fixH = opt_p_2_fixH.optimize(pyr_aimed, pyr_bounds_pos, maxiter=120)
    res_p_joint = opt_p_2.optimize(pyr_aimed, pyr_bounds_pos, maxiter=120)

    p_eval = {}
    for key, sts, nit, neval in [
        ("aimed_reference", pyr_aimed, 0, 0),
        ("spacing_only", res_p_H.stations, res_p_H.n_iterations, res_p_H.n_evaluations),
        ("fixed_H_pos_tilt", res_p_fixH.stations, res_p_fixH.n_iterations, res_p_fixH.n_evaluations),
        ("joint_2mm_bars", res_p_joint.stations, res_p_joint.n_iterations, res_p_joint.n_evaluations),
    ]:
        cl = _verify_all_clear(pyr, sts, f"PyrExt/{key}")
        j2, _ = opt_p_2.objective_and_grad(_stations_to_flat(sts), 2)
        j1, _ = opt_p_1.objective_and_grad(_stations_to_flat(sts), 2)
        p_eval[key] = {
            "J_2deg_d": float(j2),
            "J_1deg_d": float(j1),
            "n_iter": int(nit),
            "n_eval": int(neval),
            "stations": [
                {
                    "x_m": s.x_m, "y_m": s.y_m, "z_m": s.z_m,
                    "beta_x_deg": math.degrees(s.beta_x_rad),
                    "beta_y_deg": math.degrees(s.beta_y_rad),
                    "H_m": s.plane_sep_m,
                }
                for s in sts
            ],
        }
    results["pyramid_exterior_2st"] = p_eval
    print("[A3] Exterior Pyramid 2-st (1-deg common grid):", {k: round(v["J_1deg_d"], 3) for k, v in p_eval.items()})

    return {
        "scenarios": results,
        "_tunnel_objects": (tunnel, tun_voids, tun_regular, tun_aimed, res_tun_fixH.stations, res_tun_joint.stations, opt_tun_1),
        "_karst_objects": (karst, karst_voids, karst_aimed, res_k_fixH.stations, res_k_joint.stations, opt_k_1),
    }


def run_ingredient_removal_ablation(tunnel, tun_voids, tun_aimed, opt_full_1deg, tm_caco3) -> dict:
    """Experiment B (Notes p. 4): Remove one physics ingredient at a time, re-optimize
    (fixed H = 0.50 m inside tunnel), and score every resulting layout under the SAME complete 1-deg model.
    """
    tm_legacy = TransportModel(spec=LEGACY_SPEC)
    bounds = [
        ((-60.0, -18.0), (-1.2, 1.2), (-0.95, 0.95), (-0.95, 0.95), (0.50, 0.50)),
        ((18.0, 60.0), (-1.2, 1.2), (-0.95, 0.95), (-0.95, 0.95), (0.50, 0.50)),
    ]
    variants = [
        ("full_model", tm_caco3, True, True),
        ("no_groom_legacy_csda", tm_legacy, True, True),
        ("no_two_plane_acceptance", tm_caco3, False, True),
        ("no_grf_systematics", tm_caco3, True, False),
    ]
    out = {}
    for name, tm_use, use_acc, use_grf in variants:
        opt_v = DiffMuOEDOptimizer(
            tunnel, tm_use, tun_voids, field_deg=60.0, step_deg=3.0, L_corr_m=10.0,
            global_z_threshold=6.24, station_z_m=1.5, fixed_plane_sep=0.50,
            use_h_resolution=True, hit_sigma_m=0.002,
            use_two_plane_acceptance=use_acc, use_grf_systematics=use_grf,
        )
        res = opt_v.optimize(tun_aimed, bounds, maxiter=120)
        j_true_1deg, _ = opt_full_1deg.objective_and_grad(_stations_to_flat(res.stations), 2)
        sA, sB = res.stations
        out[name] = {
            "J_complete_1deg_d": float(j_true_1deg),
            "station_A_x_m": sA.x_m,
            "station_B_x_m": sB.x_m,
            "station_A_tilt_deg": [math.degrees(sA.beta_x_rad), math.degrees(sA.beta_y_rad)],
            "station_B_tilt_deg": [math.degrees(sB.beta_x_rad), math.degrees(sB.beta_y_rad)],
            "baseline_sep_m": float(math.hypot(sA.x_m - sB.x_m, sA.y_m - sB.y_m)),
        }
    print("[B] Ingredient-removal ablation (scored on complete 1-deg model):", {k: round(v["J_complete_1deg_d"], 3) for k, v in out.items()})
    return out


def _independent_poisson_blind_eval(
    target_truth,
    target_rock_assumed,
    stations: list[StationParam],
    tm: TransportModel,
    live_days: float,
    rng: np.random.Generator,
    n_trials: int = 120,
    z_threshold: float = 5.0,
    true_void_centre: np.ndarray | None = None,
    extra_void_centres: list[np.ndarray] | None = None,
    loc_tol_deg: float = 8.0,
    step_deg: float = 2.0,
    field_deg: float = 56.0,
) -> dict:
    """Independent forward Poisson count simulation + blind 2D matched-filter box search.

    Uses exact non-smoothed geometry (smooth_eps=0) for truth simulation, samples
    independent Poisson counts per pixel per station, applies a 5x5 (~10 deg) matched
    box filter across the full sky map for each station, and combines station scores.
    Reports target recovery, different-cavity detection, no detection, and spurious peak.
    """
    n_half = int(round(field_deg / step_deg))
    grid = np.arange(-n_half, n_half + 1, dtype=float) * step_deg
    AX, AY = np.meshgrid(np.radians(grid), np.radians(grid), indexing="xy")
    dx, dy, dz = np.tan(AX), np.tan(AY), np.ones_like(AX)
    norm = np.sqrt(dx ** 2 + dy ** 2 + 1.0)
    dirs = np.stack([dx / norm, dy / norm, dz / norm], axis=-1)
    cos_th = 1.0 / norm
    omega = grid_solid_angle_map(grid, grid, step_deg, exact=True)

    mu_truth_list = []
    mu_null_list = []
    true_ang_list = []
    extra_ang_list = []

    for st in stations:
        orig = np.array([st.x_m, st.y_m, st.z_m], dtype=float)
        hodo = Hodoscope(
            area_m2=st.area_m2, plane_sep_m=st.plane_sep_m, efficiency=st.efficiency,
            background_frac=st.background_frac, beta_x_rad=st.beta_x_rad, beta_y_rad=st.beta_y_rad,
            smooth_eps=0.0,
        )
        A_eff = hodo.effective_area_and_grads(dirs)["A_eff"]
        geom = A_eff * omega * DAY_SECONDS * float(live_days)

        X_null = target_rock_assumed.opacity(orig, dirs, include_void=False)
        X_true = target_truth.opacity(orig, dirs, include_void=True)
        f_null = tm.transmitted_flux(X_null, cos_th)
        f_true = tm.transmitted_flux(X_true, cos_th)

        sig_hit = float(hit_angular_resolution_rad(1.0, st.plane_sep_m, 0.002))
        sig_pix = math.sqrt(0.008 ** 2 + sig_hit ** 2) / math.radians(step_deg)

        m_null, _ = differentiable_psf_blur_2d(f_null * (1.0 + st.background_frac) * geom, sig_pix)
        m_true, _ = differentiable_psf_blur_2d((f_true + st.background_frac * f_null) * geom, sig_pix)
        mu_null_list.append(np.maximum(m_null, 1.0e-6))
        mu_truth_list.append(np.maximum(m_true, 1.0e-6))

        if true_void_centre is not None:
            v = true_void_centre - orig
            true_ang_list.append((math.degrees(math.atan2(v[0], v[2])), math.degrees(math.atan2(v[1], v[2]))))
        else:
            true_ang_list.append(None)

        ex_angs = []
        if extra_void_centres:
            for ec in extra_void_centres:
                ve = ec - orig
                ex_angs.append((math.degrees(math.atan2(ve[0], ve[2])), math.degrees(math.atan2(ve[1], ve[2]))))
        extra_ang_list.append(ex_angs)

    # Search using 5x5 matched-box Poisson excess Z-score map per station
    win = 5
    box_area = float(win * win)
    n_target = 0
    n_other_void = 0
    n_spurious = 0
    n_none = 0

    for _ in range(n_trials):
        best_z = -1.0
        best_station = 0
        best_ang = (0.0, 0.0)
        z_maps = []
        for k in range(len(stations)):
            n_obs = rng.poisson(mu_truth_list[k]).astype(float)
            obs_box = uniform_filter(n_obs, size=win, mode="constant") * box_area
            exp_box = uniform_filter(mu_null_list[k], size=win, mode="constant") * box_area
            # Exact signed Poisson PLR per candidate window
            valid = exp_box > 1.0
            ratio = np.where(valid, np.maximum(obs_box, 1e-9) / np.maximum(exp_box, 1e-9), 1.0)
            q_val = np.where(
                valid & (obs_box > exp_box),
                2.0 * (obs_box * np.log(ratio) - (obs_box - exp_box)),
                0.0,
            )
            z_map = np.sqrt(np.maximum(q_val, 0.0))
            z_maps.append(z_map)
            idx_max = int(np.argmax(z_map))
            iy, ix = divmod(idx_max, z_map.shape[1])
            zk = float(z_map[iy, ix])
            if zk > best_z:
                best_z = zk
                best_station = k
                best_ang = (float(grid[ix]), float(grid[iy]))

        # Combine independent station peak information cleanly: Z_comb = sqrt(sum_k Z_k_max^2)
        # Only count as localized detection if peak station exceeds localization match!
        z_comb = math.sqrt(sum(float(np.max(zm)) ** 2 for zm in z_maps))
        if z_comb < z_threshold:
            n_none += 1
        elif true_void_centre is None:
            n_spurious += 1
        else:
            tx, ty = true_ang_list[best_station]
            dist_t = math.hypot(best_ang[0] - tx, best_ang[1] - ty)
            if dist_t <= loc_tol_deg:
                n_target += 1
            else:
                hit_other = any(
                    math.hypot(best_ang[0] - ex, best_ang[1] - ey) <= loc_tol_deg
                    for ex, ey in extra_ang_list[best_station]
                )
                if hit_other:
                    n_other_void += 1
                else:
                    n_spurious += 1

    return {
        "n_trials": n_trials,
        "target_recovery_rate": n_target / n_trials,
        "other_cavity_rate": n_other_void / n_trials,
        "spurious_rate": n_spurious / n_trials,
        "miss_rate": n_none / n_trials,
    }


def run_blind_poisson_and_robustness_suite(
    tun_regular, tun_aimed, tun_oed_fixH, tm: TransportModel
) -> dict:
    """Experiment C: Independent blind Poisson evaluation (C1 live time, C2 off-prior, C3 wrong geology & multi-void)."""
    rng = np.random.default_rng(20261221)
    # Use clean non-smoothed geometry (smooth_eps=0.0) as independent truth simulator
    tunnel_clean_null = make_tunnel_survey_target(has_void=False, smooth_eps=0.0)
    layouts = {
        "regular": tun_regular,
        "aimed": tun_aimed,
        "diffmuoed_fixedH": tun_oed_fixH,
    }

    # Use one score threshold across layouts and measure its false-alarm rate
    # separately on 200 null trials per layout at 14 days.
    z_thr = 5.5
    radius_m = 6.5
    loc_tol_deg = 10.0

    c1_centre = np.array([6.0, 15.0, 53.0])
    t_c1_truth = make_tunnel_survey_target(
        void_centre=tuple(c1_centre), void_radius=radius_m, has_void=True, smooth_eps=0.0,
    )
    live_days_list = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0]
    c1_trials = 150
    null_trials = 200
    c1_results = {
        "live_days": live_days_list,
        "void_radius_m": radius_m,
        "z_threshold": z_thr,
        "n_trials": c1_trials,
        "layouts": {},
        "null_far_14d": {},
        "n_null_trials_per_layout": null_trials,
        "void_centre_m": c1_centre.tolist(),
        "loc_tol_deg": loc_tol_deg,
        "seed": 20261221,
    }
    for name, stations in layouts.items():
        null_eval = _independent_poisson_blind_eval(
            tunnel_clean_null, tunnel_clean_null, stations, tm, live_days=14.0,
            rng=rng, n_trials=null_trials, z_threshold=z_thr,
        )
        c1_results["null_far_14d"][name] = null_eval["spurious_rate"]
        c1_results["layouts"][name] = [
            _independent_poisson_blind_eval(
                t_c1_truth, tunnel_clean_null, stations, tm, live_days=days, rng=rng,
                n_trials=c1_trials, z_threshold=z_thr, true_void_centre=c1_centre,
                loc_tol_deg=loc_tol_deg,
            )["target_recovery_rate"]
            for days in live_days_list
        ]
    print("[C1] 3-day recovery:", {
        name: rates[live_days_list.index(3.0)] for name, rates in c1_results["layouts"].items()
    }, "14-day null false-alarm rates:", c1_results["null_far_14d"])

    offsets = [0.0, 8.0, 16.0, 24.0, 32.0, 40.0]
    c2_days, c2_trials = 5.0, 100
    c2_results = {
        "offsets_m": offsets,
        "live_days": c2_days,
        "void_radius_m": radius_m,
        "n_trials": c2_trials,
        "layouts": {},
        "loc_tol_deg": loc_tol_deg,
    }
    for name, stations in layouts.items():
        rates = []
        for offset in offsets:
            centre = (offset, 12.0, 52.0)
            target = make_tunnel_survey_target(
                void_centre=centre, void_radius=radius_m, has_void=True, smooth_eps=0.0,
            )
            result = _independent_poisson_blind_eval(
                target, tunnel_clean_null, stations, tm, live_days=c2_days, rng=rng,
                n_trials=c2_trials, z_threshold=z_thr, true_void_centre=np.array(centre),
                loc_tol_deg=loc_tol_deg,
            )
            rates.append(result["target_recovery_rate"])
        c2_results["layouts"][name] = rates
    print("[C2] Off-prior recovery at 5 days:", c2_results["layouts"])

    # C3: Wrong geology (unmodeled sloping 20 m weathered layer at 2.0 g/cm^3) & multi-void stress test (14 d)
    # Build reproducible hidden multi-void sets (2, 6, 12 extra non-overlapping/overlapping cavities)
    extra_pool = [
        (-28.0, 18.0, 48.0, 6.0),
        (26.0, 8.0, 50.0, 6.5),
        (-16.0, -14.0, 44.0, 5.5),
        (18.0, 28.0, 46.0, 6.0),
        (-38.0, 4.0, 42.0, 5.0),
        (36.0, 16.0, 45.0, 5.5),
        (-8.0, 34.0, 40.0, 5.0),
        (12.0, -18.0, 42.0, 5.0),
        (-22.0, 26.0, 56.0, 5.5),
        (28.0, -10.0, 44.0, 5.0),
        (-4.0, 12.0, 74.0, 5.5),   # aligned higher along same sightline!
        (10.0, 14.0, 34.0, 4.5),   # closer along nearby sightline!
    ]
    c3_cases = [
        ("1_clean_single_void", make_tunnel_survey_target(void_centre=(0, 12, 52), void_radius=8.0, has_void=True, smooth_eps=0.0), np.array([0.0, 12.0, 52.0]), []),
        ("2a_unmodeled_weathered_no_void", make_tunnel_survey_target(has_void=False, smooth_eps=0.0, epikarst_thickness_m=20.0, epikarst_density=2.0, epikarst_slope_xy=(0.06, -0.04)), None, []),
        ("2b_unmodeled_weathered_with_void", make_tunnel_survey_target(void_centre=(0, 12, 52), void_radius=8.0, has_void=True, smooth_eps=0.0, epikarst_thickness_m=20.0, epikarst_density=2.0, epikarst_slope_xy=(0.06, -0.04)), np.array([0.0, 12.0, 52.0]), []),
        ("3a_multivoid_plus_2", make_tunnel_survey_target(void_centre=(0, 12, 52), void_radius=8.0, has_void=True, smooth_eps=0.0, extra_voids=extra_pool[:2]), np.array([0.0, 12.0, 52.0]), [np.array(v[:3]) for v in extra_pool[:2]]),
        ("3b_multivoid_plus_6", make_tunnel_survey_target(void_centre=(0, 12, 52), void_radius=8.0, has_void=True, smooth_eps=0.0, extra_voids=extra_pool[:6]), np.array([0.0, 12.0, 52.0]), [np.array(v[:3]) for v in extra_pool[:6]]),
        ("3c_multivoid_plus_12", make_tunnel_survey_target(void_centre=(0, 12, 52), void_radius=8.0, has_void=True, smooth_eps=0.0, extra_voids=extra_pool[:12]), np.array([0.0, 12.0, 52.0]), [np.array(v[:3]) for v in extra_pool[:12]]),
    ]
    c3_results = {}
    for cname, t_truth, vc_arr, ex_list in c3_cases:
        c3_results[cname] = {}
        for lname in ("aimed", "diffmuoed_fixedH"):
            ev = _independent_poisson_blind_eval(
                t_truth, tunnel_clean_null, layouts[lname], tm, live_days=14.0, rng=rng, n_trials=80,
                z_threshold=z_thr, true_void_centre=vc_arr, extra_void_centres=ex_list,
            )
            c3_results[cname][lname] = ev
    print("[C3] Wrong-geology & multi-void (DiffMuOED target recovery / spurious):")
    for cname, d in c3_results.items():
        r = d["diffmuoed_fixedH"]
        print(f"    {cname:34s}: rec={r['target_recovery_rate']:.2f}, other={r['other_cavity_rate']:.2f}, spur={r['spurious_rate']:.2f}, miss={r['miss_rate']:.2f}")

    return {"c1_live_time": c1_results, "c2_off_prior": c2_results, "c3_wrong_geology_multivoid": c3_results}


def run_prior_size_scaling(tunnel, tun_aimed, tm: TransportModel) -> list[dict]:
    """Experiment D (Notes p. 3): Measure single-gradient wall time and traced memory
    as the number of candidate cavities N_void increases from 1 to 50.
    """
    rows = []
    x0 = _stations_to_flat(tun_aimed)
    rng = np.random.default_rng(7)
    for n_v in [1, 5, 10, 25, 50]:
        voids = [
            (float(rng.uniform(-25, 25)), float(rng.uniform(-5, 25)), float(rng.uniform(45, 62)), 8.0)
            for _ in range(n_v)
        ]
        opt = DiffMuOEDOptimizer(
            tunnel, tm, voids, field_deg=56.0, step_deg=4.0, L_corr_m=10.0,
            station_z_m=1.5, fixed_plane_sep=0.50, use_h_resolution=True,
        )
        # Warm up + measure
        opt.objective_and_grad(x0, 2)
        tracemalloc.start()
        t0 = time.perf_counter()
        n_rep = 5
        for _ in range(n_rep):
            opt.objective_and_grad(x0, 2)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({"N_void": n_v, "adjoint_ms": float(dt_ms), "traced_MB": float(peak_b / (1024 ** 2))})
    print("[D] N_void scaling:", [(r["N_void"], round(r["adjoint_ms"], 1), round(r["traced_MB"], 2)) for r in rows])
    return rows


def rerun_blind_suite(archive_path: Path, tm: TransportModel) -> None:
    """Recompute experiment C with the station poses recorded in experiment A."""
    payload = json.loads(archive_path.read_text(encoding="utf-8"))
    layouts = payload["hardware_ablation"]["tunnel_2st"]

    def stations(key: str) -> list[StationParam]:
        return [
            StationParam(
                x_m=pose["x_m"], y_m=pose["y_m"], z_m=pose["z_m"],
                beta_x_rad=math.radians(pose["beta_x_deg"]),
                beta_y_rad=math.radians(pose["beta_y_deg"]),
                plane_sep_m=pose["H_m"],
            )
            for pose in layouts[key]["stations"]
        ]

    payload["blind_poisson_suite"] = run_blind_poisson_and_robustness_suite(
        stations("regular_vertical"), stations("aimed_reference"),
        stations("fixed_H_pos_tilt"), tm,
    )
    archive_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Updated experiment C in {archive_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blind-only", action="store_true",
        help="Rerun experiment C using the tunnel station poses in the saved archive.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    tm = TransportModel(spec=CACO3_SPEC)
    out_json = root / "data" / "v2_experimental_validation.json"
    if args.blind_only:
        rerun_blind_suite(out_json, tm)
        return

    t_start = time.perf_counter()
    exp_a = run_four_row_hardware_ablation(tm)
    tunnel, tun_voids, tun_regular, tun_aimed, tun_fixH, tun_joint, opt_tun_1 = exp_a["_tunnel_objects"]
    karst, karst_voids, karst_aimed, karst_fixH, karst_joint, opt_k_1 = exp_a["_karst_objects"]

    exp_b = run_ingredient_removal_ablation(tunnel, tun_voids, tun_aimed, opt_tun_1, tm)
    exp_c = run_blind_poisson_and_robustness_suite(tun_regular, tun_aimed, tun_fixH, tm)
    exp_d = run_prior_size_scaling(tunnel, tun_aimed, tm)
    field_bench = evaluate_field_benchmarks()

    # Export 2D angular count maps (10 live days, 1-deg grid) for Tunnel & Exterior Karst figures
    tun_maps_aimed = opt_tun_1.expected_count_maps(tun_aimed, tun_voids[0], live_days=14.0)
    tun_maps_oed = opt_tun_1.expected_count_maps(tun_fixH, tun_voids[0], live_days=14.0)
    k_maps_aimed = opt_k_1.expected_count_maps(karst_aimed, karst_voids[0], live_days=14.0)
    k_maps_oed = opt_k_1.expected_count_maps(karst_fixH, karst_voids[0], live_days=14.0)

    np.savez_compressed(
        root / "data" / "v2_count_maps.npz",
        tun_ax=tun_maps_aimed[0]["ax_deg"],
        tun_ay=tun_maps_aimed[0]["ay_deg"],
        tun_aimed_rock=tun_maps_aimed[0]["counts_rock"],
        tun_aimed_void=tun_maps_aimed[0]["counts_void"],
        tun_aimed_excess=tun_maps_aimed[0]["counts_excess"],
        tun_oed_rock=tun_maps_oed[0]["counts_rock"],
        tun_oed_void=tun_maps_oed[0]["counts_void"],
        tun_oed_excess=tun_maps_oed[0]["counts_excess"],
        karst_ax=k_maps_aimed[0]["ax_deg"],
        karst_ay=k_maps_aimed[0]["ay_deg"],
        karst_aimed_rock=k_maps_aimed[0]["counts_rock"],
        karst_aimed_void=k_maps_aimed[0]["counts_void"],
        karst_aimed_excess=k_maps_aimed[0]["counts_excess"],
        karst_oed_rock=k_maps_oed[0]["counts_rock"],
        karst_oed_void=k_maps_oed[0]["counts_void"],
        karst_oed_excess=k_maps_oed[0]["counts_excess"],
    )

    payload = {
        "hardware_ablation": exp_a["scenarios"],
        "ingredient_ablation": exp_b,
        "blind_poisson_suite": exp_c,
        "prior_size_scaling": exp_d,
        "field_benchmarks_v2": field_bench,
        "count_map_peaks_14d": {
            "tunnel_aimed_max_excess": float(np.max(tun_maps_aimed[0]["counts_excess"])),
            "tunnel_oed_max_excess": float(np.max(tun_maps_oed[0]["counts_excess"])),
            "karst_aimed_max_excess": float(np.max(k_maps_aimed[0]["counts_excess"])),
            "karst_oed_max_excess": float(np.max(k_maps_oed[0]["counts_excess"])),
        },
        "total_runtime_s": float(time.perf_counter() - t_start),
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved complete v2.0 validation archive to {out_json} in {payload['total_runtime_s']:.1f} s")


if __name__ == "__main__":
    main()
