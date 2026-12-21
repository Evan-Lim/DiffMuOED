# DiffMuOED

**Differentiable Optimal Experimental Design for Subsurface Transmission Muography Under Spatially Correlated Heterogeneity.**

`DiffMuOED` is an open-source Python framework for planning multi-station cosmic-ray transmission muography surveys under realistic two-plane hodoscope geometry, hit-position angular resolution, composition-dependent energy loss, Poisson counting noise, physical terrain and tunnel clearance constraints, and three-dimensional Gaussian random field (GRF) rock heterogeneity.

## Quick Start and Beginner Tunnel Tutorial

Install the package in a clean Python 3.10+ environment and run the verification suite and beginner tunnel survey example:

```bash
git clone https://github.com/Evan-Lim/DiffMuOED.git
cd DiffMuOED
python -m pip install -e ".[dev]"
PYTHONPATH=. pytest -v
PYTHONPATH=. python examples/tunnel_survey_tutorial.py
```

The tutorial (`examples/tunnel_survey_tutorial.py`) exports a sample elevation CSV (`examples/tunnel_terrain_sample.csv`) with explicit metre units and a shared tunnel-floor datum (`z = 0`), constrains two existing `0.50 m x 0.50 m` hodoscopes (`H = 0.50 m` fixed) inside accessible tunnel bays, verifies 8-corner physical clearance, prints recommended coordinates, tilt angles in degrees, and 14-day expected target track counts, and writes a field-ready site plan and cross-section plot (`examples/tunnel_survey_plan.png`).

## Reproduce the blind Poisson benchmark

Run `python -m scripts.run_v2_experimental_validation --blind-only` to update experiment C in the JSON archive using the saved tunnel station poses. Run `python -m scripts.generate_v2_figures` to regenerate the figures, including Figure 8.

## Repository Layout

- `diffmuoed/` — Installable Python package:
  - `geometry.py` — Analytic pyramid, steep tower-karst DEM, explicit access-tunnel air subtraction, sloping weathered overburden, exact non-overlapping multi-void interval union, and 8-corner tilted-frame ground clearance checks.
  - `transport.py` — Groom $\mathrm{CaCO}_3$ and Standard Rock $C^2$ cubic/bicubic transport splines, Guan et al. (2015) sea-level spectrum, MCS deflection, and monsoon/equatorial systematics.
  - `detector.py` — Exact tangent-plane solid angles, tilted two-plane coincidence acceptance, hit-position angular resolution $\sigma_{\alpha,\mathrm{hit}} = (\sqrt{2}\sigma_x/H)\cos^2\alpha$, and differentiable separable 2D Gaussian PSF blur with exact reverse-mode adjoint.
  - `inference.py` — Exact Poisson Asimov profile-likelihood ceilings, 2D matched-filter GLRT, and 2D Vitells–Gross Euler-characteristic global trial calibration.
  - `rock_grf.py` — 48-node Gauss–Legendre 3D GRF covariance (Gaussian, Matérn $\nu=3/2$, exponential), Schur-complement spatial calibration with open-sky ray filtering, dual-view parallax, and Tarantola joint microgravimetry.
  - `oed.py` — Single-pass reverse-mode (adjoint) L-BFGS-B optimizer supporting fixed-$H$ existing hardware, surface-mounted terrain-following exterior pads, weighted candidate priors, expected 2D count maps, and empirical field-campaign checks.
- `examples/` — Beginner tutorial (`tunnel_survey_tutorial.py`), sample terrain CSV, and generated site plan plot.
- `scripts/` — Deterministic reproduction pipelines:
  - `scripts/run_all_analyses.py` — Core physics, statistical ceilings, GRF covariance, and legacy audit datasets.
  - `scripts/run_computational_benchmarks.py` — Quadrature convergence, multi-kernel GRF, $K = 1\text{--}5$ adjoint scaling, and optimizer ablations.
  - `scripts/validate_pumas.py` — External muon-transport cross-validation against PUMAS (CSDA & 192,000-track stochastic BMC via `mulder`).
  - `scripts/run_v2_experimental_validation.py` — 4-row fixed-$H$ vs. joint hardware ablations on a common $1^\circ$ grid, ingredient-removal ablation, independent blind Poisson Monte Carlo evaluation (live-time curves, off-prior robustness, unmodeled sloping weathered layer, simultaneous multi-voids), and $N_{\mathrm{void}}$ scaling.
- `tests/test_diffmuoed.py` — Automated 16-test `pytest` verification suite.
- `data/` — Computed JSON benchmark archives and 2D angular count maps.
- `submission/` — Complete Springer Nature `sn-jnl` manuscript package (`manuscript.pdf`, `manuscript.tex`, `manuscript_source_bundle.zip`, `ESM_1.pdf`, `Graphical_Abstract.pdf`, `Highlights.txt`, `Submission_Checklist.md`).
- `extras/` — Supplementary LaTeX sources and non-submission archive materials.

## License

Released under the [MIT License](LICENSE).
