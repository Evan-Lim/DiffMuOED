"""Generate publication-grade vector muography figures (Fig7, Fig8, Fig9) for DiffMuOED v2.0.

Outputs vector PDFs (pdf.fonttype=42, Computer Modern math font, grayscale-safe palettes):
  - submission/Fig7.pdf: Vertical site cross-sections (Accessible Tunnel & Exterior Karst Pads)
  - submission/Fig8.pdf: Expected 2D angular count maps (solid rock, aimed excess, DiffMuOED excess)
  - submission/Fig9.pdf: Independent blind Poisson evaluation (detection prob vs live time & off-prior offset)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diffmuoed.geometry import make_batu_caves_proxy_target, make_tunnel_survey_target

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
    }
)


def make_fig7_site_cross_sections(val: dict, out_path: Path) -> None:
    tunnel = make_tunnel_survey_target()
    karst = make_batu_caves_proxy_target()
    tun_fix = val["hardware_ablation"]["tunnel_2st"]["fixed_H_pos_tilt"]["stations"]
    tun_aim = val["hardware_ablation"]["tunnel_2st"]["aimed_reference"]["stations"]
    k_fix = val["hardware_ablation"]["karst_exterior_2st"]["fixed_H_pos_tilt"]["stations"]
    k_aim = val["hardware_ablation"]["karst_exterior_2st"]["aimed_reference"]["stations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85))

    # Panel (a): Accessible Underground Tunnel cross-section along x (y = 0)
    xs = np.linspace(-105, 105, 220)
    hs = tunnel.surface_height(xs, np.zeros_like(xs))
    ax1.fill_between(xs, 0.0, hs, color="#E2E8F0", alpha=0.85, label="Limestone overburden")
    ax1.plot(xs, hs, color="#1B365D", lw=1.3)
    ax1.fill_between([-70, 70], [0, 0], [3.5, 3.5], color="white", edgecolor="#334155", lw=0.9, label="Access tunnel (3.5 m)")
    for i, (cx, cz, r) in enumerate([(-14, 52, 8), (0, 52, 8), (14, 52, 8)]):
        c = plt.Circle((cx, cz), r, facecolor="#FEE2E2", edgecolor="#B91C1C", lw=0.9, alpha=0.75, label="Cavity prior" if i == 0 else None)
        ax1.add_patch(c)
    for i, st in enumerate(tun_aim):
        ax1.plot(st["x_m"], st["z_m"], "s", color="#64748B", ms=4.5, label="Aimed ref." if i == 0 else None)
    for i, st in enumerate(tun_fix):
        bx, by = math.radians(st["beta_x_deg"]), math.radians(st["beta_y_deg"])
        nx = math.sin(bx) * math.cos(by)
        nz = math.cos(bx) * math.cos(by)
        ax1.plot(st["x_m"], st["z_m"], "^", color="#1F6F78", ms=5.5, label="DiffMuOED (fixed $H$)" if i == 0 else None)
        ax1.plot([st["x_m"], st["x_m"] + 62 * nx], [st["z_m"], st["z_m"] + 62 * nz], "--", color="#1F6F78", lw=1.1)
    ax1.set_xlim(-100, 100)
    ax1.set_ylim(-4, 140)
    ax1.set_xlabel("East-West coordinate $x$ (m)")
    ax1.set_ylabel("Elevation $z$ (m)")
    ax1.set_title("(a) Underground tunnel cross-section")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.5)
    ax1.grid(True, ls=":", lw=0.4, alpha=0.5)

    # Panel (b): Exterior Karst cliff-toe cross-section along South line (x = st0.x)
    x_slice = k_fix[0]["x_m"]
    ys = np.linspace(-150, 85, 240)
    hk = karst.surface_height(np.full_like(ys, x_slice), ys)
    ax2.fill_between(ys, 0.0, hk, color="#E2E8F0", alpha=0.85, label="Karst limestone massif")
    ax2.plot(ys, hk, color="#1B365D", lw=1.3)
    ax2.axvspan(-140, -105, ymin=0.0, ymax=0.13, color="#FEF3C7", alpha=0.85, label="Accessible valley pad")
    for i, (cy, cz, r) in enumerate([(-14, 56, 8), (-10, 58, 8), (-18, 54, 8)]):
        c = plt.Circle((cy, cz), r, facecolor="#FEE2E2", edgecolor="#B91C1C", lw=0.9, alpha=0.65, label="Cavity prior" if i == 0 else None)
        ax2.add_patch(c)
    s_aim = k_aim[0]
    s_opt = k_fix[0]
    ax2.plot(s_aim["y_m"], s_aim["z_m"], "s", color="#64748B", ms=4.5, label="Aimed pad")
    by_o = math.radians(s_opt["beta_y_deg"])
    bx_o = math.radians(s_opt["beta_x_deg"])
    ny_o = math.sin(by_o)
    nz_o = math.cos(bx_o) * math.cos(by_o)
    ax2.plot(s_opt["y_m"], s_opt["z_m"], "^", color="#1F6F78", ms=5.5, label="DiffMuOED pad")
    ax2.plot([s_opt["y_m"], s_opt["y_m"] + 125 * ny_o], [s_opt["z_m"], s_opt["z_m"] + 125 * nz_o], "--", color="#1F6F78", lw=1.1)
    ax2.set_xlim(-148, 80)
    ax2.set_ylim(-4, 148)
    ax2.set_xlabel("North-South coordinate $y$ (m)")
    ax2.set_ylabel("Elevation $z$ (m)")
    ax2.set_title("(b) Exterior karst cliff-toe cross-section")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.5)
    ax2.grid(True, ls=":", lw=0.4, alpha=0.5)

    fig.tight_layout(w_pad=1.3)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig8_angular_count_maps(maps_npz: Path, out_path: Path) -> None:
    d = np.load(maps_npz)
    ax_deg = d["tun_ax"]
    ay_deg = d["tun_ay"]
    rock = d["tun_oed_rock"]
    ex_aim = d["tun_aimed_excess"]
    ex_oed = d["tun_oed_excess"]

    # Crop to +-45 deg around zenith where tunnel hodoscope has active acceptance
    mask = (ax_deg >= -45.0) & (ax_deg <= 45.0)
    idx = np.flatnonzero(mask)
    sl = slice(idx[0], idx[-1] + 1)
    ext = [ax_deg[sl][0], ax_deg[sl][-1], ay_deg[sl][0], ay_deg[sl][-1]]

    rock_c = rock[sl, sl]
    ex_aim_c = ex_aim[sl, sl]
    ex_oed_c = ex_oed[sl, sl]
    vmax_ex = float(max(np.max(ex_aim_c), np.max(ex_oed_c)))

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    im0 = axes[0].imshow(rock_c, origin="lower", extent=ext, cmap="Blues", aspect="equal")
    axes[0].set_title("(a) Solid rock (14 d)")
    axes[0].set_xlabel(r"$a_x = \arctan(d_x/d_z)$ ($^\circ$)")
    axes[0].set_ylabel(r"$a_y = \arctan(d_y/d_z)$ ($^\circ$)")
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.05)
    cb0.set_label("Tracks / deg$^2$", fontsize=7)

    im1 = axes[1].imshow(ex_aim_c, origin="lower", extent=ext, cmap="inferno", vmin=0.0, vmax=vmax_ex, aspect="equal")
    axes[1].set_title(f"(b) Aimed excess (peak {np.max(ex_aim_c):.1f})")
    axes[1].set_xlabel(r"$a_x = \arctan(d_x/d_z)$ ($^\circ$)")

    im2 = axes[2].imshow(ex_oed_c, origin="lower", extent=ext, cmap="inferno", vmin=0.0, vmax=vmax_ex, aspect="equal")
    axes[2].set_title(f"(c) DiffMuOED excess (peak {np.max(ex_oed_c):.1f})")
    axes[2].set_xlabel(r"$a_x = \arctan(d_x/d_z)$ ($^\circ$)")
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.05)
    cb2.set_label("Excess tracks / deg$^2$", fontsize=7)

    for a in axes:
        a.grid(True, ls=":", lw=0.35, color="white", alpha=0.45)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig9_blind_evaluation(val: dict, out_path: Path) -> None:
    c1 = val["blind_poisson_suite"]["c1_live_time"]
    c2 = val["blind_poisson_suite"]["c2_off_prior"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.05), sharey=True)

    styles = [
        ("diffmuoed_fixedH", "DiffMuOED (fixed $H=0.50$ m)", "-o", "#1B365D"),
        ("aimed", "Human-aimed reference", "--s", "#1F6F78"),
        ("regular", "Regular vertical spacing", ":^", "#B91C1C"),
    ]

    # Panel (a): Detection probability vs live time (dynamic n_trials -> binomial SE)
    days = np.asarray(c1["live_days"], dtype=float)
    n_c1 = float(c1.get("n_trials", 150))
    r_c1 = float(c1.get("void_radius_m", 6.5))
    for key, label, fmt, col in styles:
        p = np.asarray(c1["layouts"][key], dtype=float)
        se = np.sqrt(np.maximum(p * (1.0 - p), 0.0) / n_c1)
        ax1.plot(days, p * 100.0, fmt, color=col, lw=1.45, ms=4.2, label=label)
        ax1.fill_between(days, np.clip((p - se) * 100, 0, 100), np.clip((p + se) * 100, 0, 100), color=col, alpha=0.14)
    ax1.set_xlabel("Survey live time (days, 2 trackers)")
    ax1.set_ylabel("Localized target recovery (%)")
    ax1.set_title(f"(a) Recovery vs. live time ($R={r_c1:.1f}$ m)")
    ax1.set_ylim(-4, 106)
    ax1.grid(True, ls=":", lw=0.45, alpha=0.6)

    # Panel (b): Off-prior robustness (dynamic live_days and n_trials)
    offs = np.asarray(c2["offsets_m"], dtype=float)
    n_c2 = float(c2.get("n_trials", 100))
    t_c2 = float(c2.get("live_days", 5.0))
    for key, label, fmt, col in styles:
        p = np.asarray(c2["layouts"][key], dtype=float)
        se = np.sqrt(np.maximum(p * (1.0 - p), 0.0) / n_c2)
        ax2.errorbar(offs, p * 100.0, yerr=se * 100.0, fmt=fmt, color=col, lw=1.4, ms=4.2, capsize=2.2)
    l_edge = ax2.axvline(14.0, color="#64748B", ls="-.", lw=1.0, label="Prior box edge ($14$ m)")
    ax2.set_xlabel("True cavity offset from assumed center (m)")
    ax2.set_title(f"(b) Off-prior robustness at {t_c2:.0f} live days")
    ax2.set_ylim(-4, 106)
    ax2.grid(True, ls=":", lw=0.45, alpha=0.6)

    handles, labels = ax1.get_legend_handles_labels()
    handles.append(l_edge)
    labels.append("Prior box edge ($14$ m)")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=True, framealpha=0.95, fontsize=7.4)

    fig.tight_layout(rect=[0.0, 0.13, 1.0, 1.0], w_pad=1.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    val = json.loads((root / "data" / "v2_experimental_validation.json").read_text())
    make_fig7_site_cross_sections(val, root / "submission" / "Fig6.pdf")
    make_fig8_angular_count_maps(root / "data" / "v2_count_maps.npz", root / "submission" / "Fig7.pdf")
    make_fig9_blind_evaluation(val, root / "submission" / "Fig8.pdf")
    print("Generated submission/Fig6.pdf, Fig7.pdf, and Fig8.pdf cleanly")


if __name__ == "__main__":
    main()
