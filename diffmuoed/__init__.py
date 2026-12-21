"""DiffMuOED: Differentiable Systematics-Aware Optimal Experimental Design
and Spatially Correlated Discovery Theory for Cosmic-Ray Transmission Muography.
"""

from .transport import (
    DAY_SECONDS,
    RHO_AIR,
    RHO_CACO3_CRYSTAL,
    RHO_LIMESTONE,
    RHO_STANDARD_ROCK,
    RHO_WATER,
    MaterialSpec,
    TransportModel,
    equatorial_flux_factor,
    guan_gaisser_flux,
    integrated_flux,
    mcs_rms_deflection,
    radiative_straggling_ratio,
    saturated_limestone_spec,
)
from .geometry import (
    KarstMassifTarget,
    PyramidTarget,
    detector_frame_corners,
    make_batu_caves_proxy_target,
    make_tunnel_survey_target,
    union_void_chord_length,
)
from .detector import (
    Hodoscope,
    convolve_psf_2d,
    exact_pixel_solid_angle,
    grid_solid_angle_map,
    hit_angular_resolution_rad,
    small_angle_solid_angle,
)
from .inference import (
    asymptotic_systematic_ceiling,
    calibrate_vitells_gross_2d,
    euler_characteristic_2d,
    exposure_for_significance,
    glrt_2d_significance,
    opacity_flux_elasticity,
    poisson_plr_stat,
    poisson_plr_sys,
    vitells_gross_p_global,
)
from .rock_grf import (
    DualViewGRFAnalysis,
    GRFCovarianceModel,
    TarantolaJointGravimetry,
)
from .oed import (
    DiffMuOEDOptimizer,
    OEDResult,
    StationParam,
    evaluate_field_benchmarks,
)

__all__ = [
    "DAY_SECONDS",
    "RHO_AIR",
    "RHO_CACO3_CRYSTAL",
    "RHO_LIMESTONE",
    "RHO_STANDARD_ROCK",
    "RHO_WATER",
    "MaterialSpec",
    "TransportModel",
    "equatorial_flux_factor",
    "guan_gaisser_flux",
    "integrated_flux",
    "mcs_rms_deflection",
    "radiative_straggling_ratio",
    "saturated_limestone_spec",
    "PyramidTarget",
    "KarstMassifTarget",
    "make_batu_caves_proxy_target",
    "Hodoscope",
    "exact_pixel_solid_angle",
    "small_angle_solid_angle",
    "grid_solid_angle_map",
    "convolve_psf_2d",
    "poisson_plr_stat",
    "poisson_plr_sys",
    "asymptotic_systematic_ceiling",
    "exposure_for_significance",
    "opacity_flux_elasticity",
    "glrt_2d_significance",
    "euler_characteristic_2d",
    "calibrate_vitells_gross_2d",
    "vitells_gross_p_global",
    "GRFCovarianceModel",
    "DualViewGRFAnalysis",
    "TarantolaJointGravimetry",
    "StationParam",
    "OEDResult",
    "DiffMuOEDOptimizer",
    "evaluate_field_benchmarks",
]
