"""Numerical part of the ringdown sensitive volume; `plots.ringdown`
draws the figure.

The volume is for a target population that each injection is reweighted
to. Its source-frame remnant mass is log normal about the target mass. Its
redshift density is proportional to dV_c/dz / (1 + z), the measure
`utils.cosmology.get_astrophysical_volume` integrates. Everything else,
including spin, keeps the injections' distribution.

The injections were drawn log-uniform in frequency and uniform in comoving
volume, so a draw with frequency f, source-frame mass M and redshift z has
weight proportional to

    p_M(M) * (M / f) / q_f(f) / (1 + z)

p_M is the target mass density, and M / f turns it into a density in
frequency, since M is proportional to 1 / f at fixed quality and redshift.
q_f is the injections' frequency density. Constant factors don't matter:
the weights are normalized to sum to one over the draws.
"""

import numpy as np
from astropy.cosmology import z_at_value
from astropy.units import Mpc
from scipy.special import logsumexp


def redshift_bounds(source_prior, cosmology):
    """Redshift range implied by the source prior's distance bounds."""
    distance = source_prior["distance"]
    zmin = z_at_value(
        cosmology.luminosity_distance, distance.minimum * Mpc
    ).value
    zmax = z_at_value(
        cosmology.luminosity_distance, distance.maximum * Mpc
    ).value
    return float(zmin), float(zmax)


def log_importance_weights(
    mass_source, frequency, redshift, source_prior, target_prior
):
    """Log of the unnormalized importance weight, per injection.

    Evaluated in log space throughout: a narrow target underflows to
    exactly zero under direct density evaluation while remaining
    perfectly representable here.
    """
    log_p = target_prior["remnant_mass_source"].ln_prob(mass_source)
    # |dM_src/df| = M_src / f, since M_src is proportional to 1/f at
    # fixed quality and redshift.
    log_jacobian = np.log(mass_source) - np.log(frequency)
    log_q_f = source_prior["frequency"].ln_prob(frequency)
    return log_p + log_jacobian - log_q_f - np.log1p(redshift)


def normalize_log_weights(log_w):
    """Turn log weights into weights that sum to one.

    Works in log space, so weights too small to represent directly still
    come out right, and a -inf entry is a weight of zero. Raises if any
    entry is NaN or +inf, or if no entry is finite.

    It doesn't check that the weights are useful: weights dominated by a
    single draw normalize fine.
    """
    log_w = np.asarray(log_w, dtype=float)
    if np.any(np.isnan(log_w)) or np.any(np.isposinf(log_w)):
        raise ValueError("importance weights are not finite")
    if not np.any(np.isfinite(log_w)):
        raise ValueError("importance weights have no finite entries")
    # Shift so the largest is 0. With a large common offset, such as
    # -1e16, the small correction logsumexp adds would be lost to
    # rounding. A new array rather than `-=`, to leave the caller's
    # array alone.
    log_w = log_w - np.max(log_w)
    total = logsumexp(log_w)
    return np.exp(log_w - total)
