"""External muon-transport cross-validation against PUMAS (via Mulder v0.3.7).

Compares DiffMuOED's Groom CaCO3 and Standard Rock C^2 transport splines directly
against Valentin Niess's PUMAS engine (Niess, Comput. Phys. Commun. 279, 2022)
in both deterministic CSDA ("continuous") and full stochastic Backward Monte Carlo
("mixed") modes using the identical GCCLY15 (Guan et al., 2016) sea-level spectrum.

Requires optional dependency: pip install mulder
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from diffmuoed.transport import CACO3_SPEC, STANDARD_ROCK_SPEC, TransportModel


def run_pumas_validation(
    X_gcm2_list: list[float] | None = None,
    zenith_deg: float = 30.0,
    bmc_events_per_node: int = 4000,
    n_energy_nodes: int = 48,
) -> dict:
    """Cross-validate DiffMuOED transport against PUMAS (CSDA & stochastic BMC)."""
    import mulder
    from mulder.materials import Material

    mulder.config.NOTIFY = False

    if X_gcm2_list is None:
        X_gcm2_list = [5000.0, 10000.0, 20000.0, 31344.0, 50000.0, 100000.0, 150000.0]

    # Define pure Groom CaCO3 (crystal density 2800 kg/m^3 for Sternheimer, I = 136.4 eV)
    if "CaCO3" not in Material.all():
        Material.define(
            "CaCO3",
            composition={
                "Ca": 40.078 / 100.086,
                "C": 12.011 / 100.086,
                "O": 47.997 / 100.086,
            },
            density=2800.0,
            I=136.4e-9,
        )

    phys = mulder.Physics()
    cm_caco3 = phys.compile("CaCO3")
    cm_rock = phys.compile("Rock")

    tm_caco3 = TransportModel(CACO3_SPEC)
    tm_rock = TransportModel(STANDARD_ROCK_SPEC)

    # CSDA E_min(X) comparison for Standard Rock and CaCO3
    emin_caco3 = []
    emin_rock = []
    for X in X_gcm2_list:
        E_p_ca = float(cm_caco3.inverse_range(X / 280.0))
        E_d_ca = float(tm_caco3.minimum_energy(X))
        emin_caco3.append(
            {
                "X_gcm2": X,
                "depth_mwe": X / 100.0,
                "E_min_pumas_GeV": E_p_ca,
                "E_min_diffmuoed_GeV": E_d_ca,
                "rel_diff_pct": (E_d_ca - E_p_ca) / E_p_ca * 100.0,
            }
        )
        E_p_rk = float(cm_rock.inverse_range(X / 265.0))
        E_d_rk = float(tm_rock.minimum_energy(X))
        emin_rock.append(
            {
                "X_gcm2": X,
                "depth_mwe": X / 100.0,
                "E_min_pumas_GeV": E_p_rk,
                "E_min_diffmuoed_GeV": E_d_rk,
                "rel_diff_pct": (E_d_rk - E_p_rk) / E_p_rk * 100.0,
            }
        )

    # Full transmitted underground flux in CaCO3 (rho = 2.50 g/cm^3) at zenith_deg
    layer = mulder.Layer(0.0, material="CaCO3", density=2500.0)
    fm_csda = mulder.Fluxmeter(
        layer, mode="continuous", reference=mulder.Reference(model="GCCLY15")
    )
    fm_bmc = mulder.Fluxmeter(
        layer, mode="mixed", reference=mulder.Reference(model="GCCLY15")
    )

    cos_th = math.cos(math.radians(zenith_deg))
    sin_th = math.sin(math.radians(zenith_deg))

    # 48-node log-space Gauss-Legendre integration over exit kinetic energy [0.05, 1e4] GeV
    u_gl, w_gl = np.polynomial.legendre.leggauss(n_energy_nodes)
    ln_lo, ln_hi = math.log(0.05), math.log(1.0e4)
    ln_e = 0.5 * (ln_hi - ln_lo) * u_gl + 0.5 * (ln_hi + ln_lo)
    w_e = 0.5 * (ln_hi - ln_lo) * w_gl
    E_nodes = np.exp(ln_e)

    flux_rows = []
    for X in X_gcm2_list:
        L_slant = X / 250.0  # metres at bulk density 2.50 g/cm^3
        z_det = -L_slant * cos_th
        pos = np.tile([0.0, 0.0, z_det], (len(E_nodes), 1))
        drc = np.tile([0.0, sin_th, cos_th], (len(E_nodes), 1))
        states = mulder.LocalStates(position=pos, direction=drc, energy=E_nodes)

        dphi_csda = np.asarray(fm_csda.flux(states), dtype=float)
        phi_csda = float(np.sum(dphi_csda * E_nodes * w_e))

        res_bmc = fm_bmc.flux(states, events=bmc_events_per_node)
        arr_bmc = np.asarray(res_bmc)
        dphi_bmc = arr_bmc[..., 0].astype(float)
        sig_bmc = arr_bmc[..., 1].astype(float)
        phi_bmc = float(np.sum(dphi_bmc * E_nodes * w_e))
        err_bmc = float(np.sqrt(np.sum((sig_bmc * E_nodes * w_e) ** 2)))

        phi_diff = float(tm_caco3.transmitted_flux(X, cos_th))
        flux_rows.append(
            {
                "X_gcm2": X,
                "depth_mwe": X / 100.0,
                "E_min_pumas_GeV": float(cm_caco3.inverse_range(X / 280.0)),
                "E_min_diffmuoed_GeV": float(tm_caco3.minimum_energy(X)),
                "flux_diffmuoed": phi_diff,
                "flux_pumas_csda": phi_csda,
                "flux_pumas_bmc": phi_bmc,
                "flux_pumas_bmc_sigma": err_bmc,
                "rel_diff_vs_csda_pct": (phi_diff - phi_csda) / phi_csda * 100.0,
                "rel_diff_vs_bmc_pct": (phi_diff - phi_bmc) / phi_bmc * 100.0,
                "pumas_straggling_pct": (phi_bmc - phi_csda) / phi_csda * 100.0,
            }
        )

    return {
        "mulder_version": getattr(mulder, "__version__", "unknown"),
        "zenith_deg": zenith_deg,
        "bmc_tracks_per_depth": bmc_events_per_node * n_energy_nodes,
        "emin_standard_rock": emin_rock,
        "emin_caco3": emin_caco3,
        "flux_caco3_30deg": flux_rows,
    }


def main():
    root = Path(__file__).resolve().parent.parent
    out_path = root / "data" / "pumas_validation.json"
    results = run_pumas_validation()
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved PUMAS cross-validation to {out_path}")
    for row in results["flux_caco3_30deg"]:
        print(
            f"  {row['depth_mwe']:6.1f} m.w.e.: "
            f"E_min {row['E_min_diffmuoed_GeV']:6.2f} vs {row['E_min_pumas_GeV']:6.2f} GeV | "
            f"Flux {row['flux_diffmuoed']:.4e} vs CSDA {row['flux_pumas_csda']:.4e} ({row['rel_diff_vs_csda_pct']:+.2f}%) "
            f"| BMC {row['flux_pumas_bmc']:.4e} ({row['rel_diff_vs_bmc_pct']:+.2f}%, strag {row['pumas_straggling_pct']:+.2f}%)"
        )


if __name__ == "__main__":
    main()
