"""0-D velocity-space AMR machinery: tree node, sample fitting, and initial refinement."""
from .group import (VelocityGroup, fit_maxent_weights, initial_refine,
                    amr_info_loss_threshold, coarsen_error_floor,
                    mu_is_realizable)

__all__ = ["VelocityGroup", "fit_maxent_weights", "initial_refine",
           "amr_info_loss_threshold", "coarsen_error_floor",
           "mu_is_realizable"]
