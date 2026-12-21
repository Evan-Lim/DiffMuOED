"""Beginner-friendly tunnel muography survey planning tutorial for DiffMuOED.

Follows a concrete field scenario: a team has two existing 0.50 m x 0.50 m
scintillator hodoscopes (fixed plane separation H = 0.50 m, efficiency 0.90)
and access to a 140 m horizontal tunnel beneath a limestone hill. A geologist
suspects a cavity somewhere in a 28 m x 20 m zone above the tunnel.

This script:
  1. Loads (or exports) a small terrain CSV in metres with a shared height datum.
  2. Defines accessible tunnel positions, detector dimensions, tilt limits,
     and candidate cavity locations while keeping hardware plane separation H fixed.
  3. Compares a human-aimed reference against DiffMuOED (fixed H = 0.50 m).
  4. Prints recommended coordinates, tilt angles in degrees, physical clearance,
     expected track counts in the target direction over 14 live days, and scores.
  5. Saves a field-ready site plan + cross-section plot with detector normal arrows.

Usage:
    python examples/tunnel_survey_tutorial.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diffmuoed import (
    DiffMuOEDOptimizer,
    StationParam,
    TransportModel,
    make_tunnel_survey_target,
)
from diffmuoed.transport import CACO3_SPEC


def export_sample_terrain_csv(target, csv_path: Path) -> None:
    """Write terrain elevation grid (metres, shared z = 0 tunnel-floor datum) to CSV."""
    xs = target.x_grid[::3]
    ys = target.y_grid[::3]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    H = target.surface_height(X, Y)
    header = "x_m,y_m,surface_elevation_m_above_tunnel_floor"
    rows = np.column_stack([X.ravel(), Y.ravel(), H.ravel()])
    np.savetxt(csv_path, rows, delimiter=",", header=header, comments="", fmt="%.2f")


def aim_angles(origin: np.ndarray, target_pt: np.ndarray) -> tuple[float, float]:
    """Compute (beta_x_rad, beta_y_rad) pointing detector normal directly at target_pt."""
    v = target_pt - origin
    v = v / np.linalg.norm(v)
    by = float(np.arcsin(np.clip(v[1], -0.98, 0.98)))
    bx = float(np.arctan2(v[0], max(v[2], 1.0e-6)))
    return bx, by


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    tunnel = make_tunnel_survey_target(smooth_eps=0.35)
    csv_path = out_dir / "tunnel_terrain_sample.csv"
    export_sample_terrain_csv(tunnel, csv_path)
    print(f"Exported sample terrain elevation grid (shared z = 0 datum) to: {csv_path}")

    # 1. Specify candidate cavity hypotheses (x, y, z, radius) in metres above z = 0
    candidate_cavities = [
        (0.0, 12.0, 52.0, 8.0),
        (-14.0, 12.0, 52.0, 8.0),
        (14.0, 12.0, 52.0, 8.0),
        (0.0, 22.0, 56.0, 8.0),
        (0.0, 2.0, 48.0, 8.0),
    ]
    centroid = np.array([0.0, 12.0, 52.0])

    # 2. Existing hardware (fixed H = 0.50 m, 0.25 m^2 area, 90% efficiency) inside tunnel
    #    Two accessible tunnel bays enforcing >= 36 m stereo parallax baseline:
    #    West bay x in [-60, -18] m, East bay x in [18, 60] m, y in [-1.2, 1.2] m, z = 1.5 m
    st_ref = [
        StationParam(-30.0, 0.0, 1.5, *aim_angles(np.array([-30.0, 0.0, 1.5]), centroid), 0.50),
        StationParam(30.0, 0.0, 1.5, *aim_angles(np.array([30.0, 0.0, 1.5]), centroid), 0.50),
    ]
    bounds = [
        ((-60.0, -18.0), (-1.2, 1.2), (-0.95, 0.95), (-0.95, 0.95), (0.50, 0.50)),
        ((18.0, 60.0), (-1.2, 1.2), (-0.95, 0.95), (-0.95, 0.95), (0.50, 0.50)),
    ]

    # 3. Optimize positions and tilts with H strictly fixed at 0.50 m
    tm = TransportModel(spec=CACO3_SPEC)
    opt = DiffMuOEDOptimizer(
        target=tunnel,
        transport=tm,
        prior_voids=candidate_cavities,
        field_deg=60.0,
        step_deg=3.0,
        L_corr_m=10.0,
        global_z_threshold=6.24,
        station_z_m=1.5,
        fixed_plane_sep=0.50,
        use_h_resolution=True,
        hit_sigma_m=0.002,
    )
    res = opt.optimize(st_ref, bounds, maxiter=120)

    # 4. Print field-ready summary and verify physical tunnel clearance
    print("\n=== Tunnel Survey Plan Summary (Fixed Existing Hardware: H = 0.50 m) ===")
    print(f"Reference aimed score J:  {res.initial_T5_global_days:.2f} days")
    print(f"DiffMuOED fixed-H score J:{res.expected_T5_global_days:.2f} days ({res.n_iterations} iters, {res.n_evaluations} evals)")

    maps_ref = opt.expected_count_maps(st_ref, candidate_cavities[0], live_days=14.0)
    maps_opt = opt.expected_count_maps(res.stations, candidate_cavities[0], live_days=14.0)

    for idx, st in enumerate(res.stations):
        cl = tunnel.check_station_clearance(
            np.array([st.x_m, st.y_m, st.z_m]), st.beta_x_rad, st.beta_y_rad, 0.50, st.plane_sep_m
        )
        peak_ex = float(np.max(maps_opt[idx]["counts_excess"]))
        peak_rock = float(maps_opt[idx]["counts_rock"][np.unravel_index(np.argmax(maps_opt[idx]["counts_excess"]), maps_opt[idx]["counts_excess"].shape)])
        print(
            f"  Station {idx + 1}: x = {st.x_m:+.2f} m, y = {st.y_m:+.2f} m, z = {st.z_m:.2f} m "
            f"(in_tunnel={cl['in_tunnel']}, clear={cl['is_clear']})"
        )
        print(
            f"             tilts: beta_x = {math.degrees(st.beta_x_rad):+.1f} deg, "
            f"beta_y = {math.degrees(st.beta_y_rad):+.1f} deg, H = {st.plane_sep_m:.2f} m"
        )
        print(
            f"             14-day peak bin (2 deg): {peak_rock:.1f} rock tracks, "
            f"+{peak_ex:.1f} excess tracks"
        )

    # 5. Draw field-ready site plan (top view + vertical cross-section) with detector normals
    fig, (ax_plan, ax_sec) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    xs = np.linspace(-80, 80, 120)
    ys = np.linspace(-45, 55, 100)
    Xg, Yg = np.meshgrid(xs, ys, indexing="xy")
    Hg = tunnel.surface_height(Xg, Yg)
    cs = ax_plan.contour(Xg, Yg, Hg, levels=np.arange(20, 120, 20), colors="#94A3B8", linewidths=0.8)
    ax_plan.clabel(cs, fmt="%d m", fontsize=7)
    ax_plan.axhspan(-2.0, 2.0, xmin=0.06, xmax=0.94, color="#E2E8F0", alpha=0.8, label="Accessible tunnel")
    for i, (cx, cy, cz, r) in enumerate(candidate_cavities):
        circ = plt.Circle((cx, cy), r, fill=False, edgecolor="#B91C1C", ls="--", lw=1.0, label="Candidate cavities" if i == 0 else None)
        ax_plan.add_patch(circ)
    for idx, st in enumerate(res.stations):
        n_vec = np.array([
            math.sin(st.beta_x_rad) * math.cos(st.beta_y_rad),
            math.sin(st.beta_y_rad),
            math.cos(st.beta_x_rad) * math.cos(st.beta_y_rad),
        ])
        ax_plan.plot(st.x_m, st.y_m, "o", color="#1B365D", ms=7, label="DiffMuOED station" if idx == 0 else None)
        ax_plan.annotate(
            "", xy=(st.x_m + 22 * n_vec[0], st.y_m + 22 * n_vec[1]), xytext=(st.x_m, st.y_m),
            arrowprops=dict(arrowstyle="->", color="#1F6F78", lw=2.0),
        )
        ax_plan.text(st.x_m, st.y_m - 6.5, f"S{idx + 1} ({st.x_m:+.1f} m)", ha="center", fontsize=8, color="#1B365D")
    ax_plan.set_xlim(-75, 75); ax_plan.set_ylim(-35, 45)
    ax_plan.set_xlabel("East-West x (m)"); ax_plan.set_ylabel("North-South y (m)")
    ax_plan.set_title("(a) Site plan with terrain contours & detector normals")
    ax_plan.legend(loc="upper right", fontsize=7.5)
    ax_plan.set_aspect("equal")

    # Vertical cross-section along x (y = 0 tunnel line and y = 12 m cavity plane)
    x_sec = np.linspace(-110, 110, 200)
    h_sec = tunnel.surface_height(x_sec, np.zeros_like(x_sec))
    ax_sec.fill_between(x_sec, 0, h_sec, color="#E2E8F0", alpha=0.7, label="Limestone overburden")
    ax_sec.plot(x_sec, h_sec, color="#1B365D", lw=1.4)
    ax_sec.fill_between([-70, 70], [0, 0], [3.5, 3.5], color="white", edgecolor="#475569", lw=1.0, label="Surveyed tunnel (3.5 m high)")
    for i, (cx, cy, cz, r) in enumerate(candidate_cavities[:3]):
        c_sec = plt.Circle((cx, cz), r, facecolor="#FEE2E2", edgecolor="#B91C1C", lw=1.0, label="Target cavity prior" if i == 0 else None)
        ax_sec.add_patch(c_sec)
    for idx, st in enumerate(res.stations):
        n_vec = np.array([
            math.sin(st.beta_x_rad) * math.cos(st.beta_y_rad),
            math.sin(st.beta_y_rad),
            math.cos(st.beta_x_rad) * math.cos(st.beta_y_rad),
        ])
        ax_sec.plot(st.x_m, st.z_m, "^", color="#1F6F78", ms=7)
        ax_sec.plot([st.x_m, st.x_m + 65 * n_vec[0]], [st.z_m, st.z_m + 65 * n_vec[2]], "--", color="#1F6F78", lw=1.2)
    ax_sec.set_xlim(-100, 100); ax_sec.set_ylim(-4, 120)
    ax_sec.set_xlabel("East-West x (m)"); ax_sec.set_ylabel("Elevation z above tunnel floor (m)")
    ax_sec.set_title("(b) Vertical cross-section along tunnel")
    ax_sec.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    fig_path = out_dir / "tunnel_survey_plan.png"
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    print(f"Saved field-ready site plan figure to: {fig_path}")


if __name__ == "__main__":
    main()
