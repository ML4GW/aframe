import numpy as np
import pytest
from astropy.cosmology import Planck15
from bilby.core.prior import LogUniform, PriorDict, Uniform
from bilby.gw.prior import UniformComovingVolume
from plots.core.ringdown_stats import (
    log_importance_weights,
    normalize_log_weights,
    redshift_bounds,
    redshift_ratio_norm,
)


@pytest.fixture
def source_prior():
    prior = PriorDict()
    prior["frequency"] = LogUniform(100, 1000)
    prior["quality"] = Uniform(8, 20)
    prior["distance"] = UniformComovingVolume(
        100, 1000, name="luminosity_distance", cosmology=Planck15
    )
    return prior


def test_redshift_bounds(source_prior):
    zmin, zmax = redshift_bounds(source_prior, Planck15)
    assert abs(zmin - 0.0222) < 1e-3
    assert abs(zmax - 0.1980) < 1e-3


def test_redshift_ratio_norm(source_prior):
    zmin, zmax = redshift_bounds(source_prior, Planck15)
    c_z = redshift_ratio_norm(zmin, zmax, Planck15)
    assert abs(c_z - 1.14582999) < 1e-6


def test_weight_is_proportional_to_closed_form(source_prior):
    """The weight is the closed form times a constant. Constancy is the
    assertion, not the value."""
    from priors.priors import log_normal_remnant_mass

    rng = np.random.default_rng(0)
    f = np.exp(rng.uniform(np.log(100), np.log(1000), 500))
    q = rng.uniform(8, 20, 500)
    d = rng.uniform(100, 1000, 500)
    from astropy.cosmology import z_at_value
    from astropy.units import Mpc

    z = z_at_value(Planck15.luminosity_distance, d * Mpc).value
    from ledger.injections import MSUN, C, G

    m_det = (
        (1 / (2 * np.pi))
        * (C**3 / (G * f))
        * (1 - 0.63 * (2 / q) ** (2 / 3))
        / MSUN
    )
    m_src = m_det / (1 + z)

    target, _ = log_normal_remnant_mass(80.0, sigma=0.1)
    zmin, zmax = redshift_bounds(source_prior, Planck15)
    c_z = redshift_ratio_norm(zmin, zmax, Planck15)
    log_w = log_importance_weights(m_src, f, z, source_prior, target, c_z)
    oracle = target["remnant_mass_source"].prob(m_src) * m_src / (1 + z)
    ratio = np.exp(log_w) / oracle
    # The constant is ln(10) * C_z under the stated
    # convention. Tolerance follows bilby's interpolated distance prior,
    # not machine precision.
    assert np.allclose(ratio, ratio[0], rtol=1e-6)
    assert abs(ratio[0] / (np.log(10) * c_z) - 1) < 1e-6


@pytest.mark.parametrize(
    ("log_w", "message"),
    [
        ([-1.0, np.nan], "not finite"),
        ([-np.inf, -np.inf], "no finite"),
        ([], "no finite"),
    ],
)
def test_normalize_log_weights_rejects_unusable_weights(log_w, message):
    with pytest.raises(ValueError, match=message):
        normalize_log_weights(np.array(log_w))


def test_normalize_log_weights_unequal_under_large_offset():
    """A large common offset leaves the ratio of two weights intact."""
    w = normalize_log_weights(np.array([-1e16, -1e16 - 2]))
    np.testing.assert_allclose(w, np.array([0.88079708, 0.11920292]))


def test_support_coverage_reproduces_the_250_case(source_prior):
    """Coverage is 0.249103873 under the TARGET z measure."""
    from plots.core.ringdown_stats import support_coverage

    got = support_coverage(250.0, 0.1, source_prior, Planck15)
    assert abs(got - 0.249103873) < 1e-6
    got3 = support_coverage(250.0, 0.3, source_prior, Planck15)
    assert abs(got3 - 0.400856537) < 1e-6


def test_conditioning_shifts_marginals_above_the_warning_floor(source_prior):
    """Conditioning applies at any coverage < 1."""
    from plots.core.ringdown_stats import (
        conditioned_means,
        support_coverage,
    )

    cov = support_coverage(190.0, 0.1, source_prior, Planck15)
    assert abs(cov - 0.96035231) < 1e-6
    assert cov > 0.95  # above the default coverage_floor: no warning

    means = conditioned_means(190.0, 0.1, source_prior, Planck15)
    assert abs(means["quality"] - 14.11216) < 1e-4
    assert abs(means["redshift"] - 0.144986) < 1e-5


def test_effective_sample_size():
    from plots.core.ringdown_stats import effective_sample_size

    assert abs(effective_sample_size(np.full(100, 0.01)) - 100.0) < 1e-9
    assert (
        abs(effective_sample_size(np.array([0.0, 0.0, 0.0, 1.0])) - 1.0) < 1e-9
    )
