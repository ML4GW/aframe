import astropy.cosmology as cosmo
import numpy as np
from bilby.core.prior import (
    ConditionalPowerLaw,
    ConditionalPriorDict,
    ConditionalUniform,
    Constraint,
    Cosine,
    Gaussian,
    LogNormal,
    LogUniform,
    PowerLaw,
    PriorDict,
    Sine,
    Triangular,
    Uniform,
)
from bilby.gw.prior import UniformComovingVolume, UniformSourceFrame
from utils.cosmology import DEFAULT_COSMOLOGY

from priors.utils import (
    mass_condition_powerlaw,
    mass_condition_uniform,
    mass_constraints,
)

# Unit names
msun = r"$M_{\odot}$"
mpc = "Mpc"
rad = "rad"


def uniform_extrinsic() -> PriorDict:
    """
    Define a Bilby `PriorDict` containing distributions that are
    uniform over the allowed ranges of extrinsic binary black hole
    parameters.
    """
    prior = PriorDict()
    prior["dec"] = Cosine()
    prior["ra"] = Uniform(0, 2 * np.pi)
    prior["theta_jn"] = Sine()
    prior["phase"] = Uniform(0, 2 * np.pi)

    return prior


def uniform_spin() -> PriorDict:
    """
    Define a Bilby `PriorDict` containing distributions that are
    uniform over the allowed ranges of binary black hole spin
    parameters.
    """
    prior = PriorDict()
    prior["psi"] = Uniform(0, np.pi)
    prior["a_1"] = Uniform(0, 0.998)
    prior["a_2"] = Uniform(0, 0.998)
    prior["tilt_1"] = Sine(unit=rad)
    prior["tilt_2"] = Sine(unit=rad)
    prior["phi_12"] = Uniform(0, 2 * np.pi)
    prior["phi_jl"] = Uniform(0, 2 * np.pi)
    return prior


def nonspin_bbh(cosmology: cosmo.Cosmology = DEFAULT_COSMOLOGY) -> PriorDict:
    """
    Define a Bilby `PriorDict` that describes a reasonable population
    of non-spinning binary black holes

    Masses are defined in the detector frame.

    Args:
        cosmology:
            An `astropy` cosmology, used to determine redshift sampling

    Returns:
        prior:
            `PriorDict` describing the binary black hole population
        detector_frame_prior:
            Boolean indicating which frame masses are defined in
    """
    prior = uniform_extrinsic()
    prior["mass_1"] = Uniform(5, 100, unit=msun)
    prior["mass_2"] = Uniform(5, 100, unit=msun)
    prior["mass_ratio"] = Constraint(0, 1)
    prior["redshift"] = UniformSourceFrame(
        0, 0.5, name="redshift", cosmology=cosmology
    )
    prior["psi"] = 0
    prior["a_1"] = 0
    prior["a_2"] = 0
    prior["tilt_1"] = 0
    prior["tilt_2"] = 0
    prior["phi_12"] = 0
    prior["phi_jl"] = 0

    detector_frame_prior = True
    return prior, detector_frame_prior


def spin_bbh(cosmology: cosmo.Cosmology = DEFAULT_COSMOLOGY) -> PriorDict:
    """
    Define a Bilby `PriorDict` that describes a reasonable population
    of spin-aligned binary black holes

    Masses are defined in the detector frame.

    Args:
        cosmology:
            An `astropy` cosmology, used to determine redshift sampling

    Returns:
        prior:
            `PriorDict` describing the binary black hole population
        detector_frame_prior:
            Boolean indicating which frame masses are defined in
    """
    prior = uniform_extrinsic()
    prior["mass_1"] = Uniform(5, 100, unit=msun)
    prior["mass_2"] = Uniform(5, 100, unit=msun)
    prior["mass_ratio"] = Constraint(0, 1)
    prior["redshift"] = UniformSourceFrame(
        0, 0.5, name="redshift", cosmology=cosmology
    )
    prior["psi"] = 0
    prior["a_1"] = Uniform(0, 0.998)
    prior["a_2"] = Uniform(0, 0.998)
    prior["tilt_1"] = Sine(unit=rad)
    prior["tilt_2"] = Sine(unit=rad)
    prior["phi_12"] = 0
    prior["phi_jl"] = 0

    detector_frame_prior = True
    return prior, detector_frame_prior


def end_o3_ratesandpops(
    cosmology: cosmo.Cosmology = DEFAULT_COSMOLOGY,
) -> ConditionalPriorDict:
    """
    Priors are defined to match the distributions used by the LVK's Rates and
    Populations group for BBH searches at the end of the third observing run.
    https://zenodo.org/records/7890437.

    Define a Bilby `PriorDict` that matches the distributions used
    by the LIGO Rates and Populations group for pipeline searches
    at the end of the third observing run.

    Masses are defined in the source frame.

    Args:
        cosmology:
            An `astropy` cosmology, used to determine redshift sampling

    Returns:
        prior:
            `PriorDict` describing the binary black hole population
        detector_frame_prior:
            Boolean indicating which frame masses are defined in
    """
    prior = ConditionalPriorDict(uniform_extrinsic())
    prior["mass_1"] = PowerLaw(alpha=-2.35, minimum=5, maximum=100, unit=msun)
    prior["mass_2"] = ConditionalPowerLaw(
        condition_func=mass_condition_powerlaw,
        alpha=1,
        minimum=5,
        maximum=100,
        unit=msun,
    )
    prior["redshift"] = UniformComovingVolume(
        0, 2, name="redshift", cosmology=cosmology
    )
    spin_prior = uniform_spin()
    for key, value in spin_prior.items():
        prior[key] = value
    detector_frame_prior = False
    return prior, detector_frame_prior


def end_o3_ratesandpops_nsbh(
    cosmology: cosmo.Cosmology = DEFAULT_COSMOLOGY,
) -> ConditionalPriorDict:
    """
    Priors are defined to match the distributions used by the LVK's Rates and
    Populations group for NSBH searches at the end of the third observing run.
    https://zenodo.org/records/7890437.

    Define a Bilby `PriorDict` that matches the NSBH distribution used
    by the LIGO Rates and Populations group for pipeline searches
    at the end of the third observing run.

    Masses are defined in the source frame.

    Args:
        cosmology:
            An `astropy` cosmology, used to determine redshift sampling

    Returns:
        prior:
            `PriorDict` describing the neutron star binary black hole
            population
        detector_frame_prior:
            Boolean indicating which frame masses are defined in
    """
    prior = ConditionalPriorDict(uniform_extrinsic())
    prior["mass_1"] = PowerLaw(alpha=-2.35, minimum=2.5, maximum=60, unit=msun)
    prior["mass_2"] = Uniform(1, 2.5, unit=msun)
    prior["redshift"] = UniformSourceFrame(
        0, 0.25, name="redshift", cosmology=cosmology
    )
    spin_prior = uniform_spin()
    for key, value in spin_prior.items():
        prior[key] = value
    prior["a_1"] = Uniform(0, 0.998)
    prior["a_2"] = Uniform(0, 0.4)
    detector_frame_prior = False
    return prior, detector_frame_prior


def end_o3_ratesandpops_bns(
    cosmology: cosmo.Cosmology = DEFAULT_COSMOLOGY,
) -> ConditionalPriorDict:
    """
    Priors are defined to match the distributions used by the LVK's Rates and
    Populations group for BNS searches at the end of the third observing run.
    https://zenodo.org/records/7890437.

    Define a Bilby `PriorDict` that matches the BNS distribution used
    by the LIGO Rates and Populations group for pipeline searches
    at the end of the third observing run.

    Masses are defined in the source frame.

    Args:
        cosmology:
            An `astropy` cosmology, used to determine redshift sampling

    Returns:
        prior:
            `PriorDict` describing the binary neutron star population
        detector_frame_prior:
            Boolean indicating which frame masses are defined in
    """
    prior = ConditionalPriorDict(uniform_extrinsic())
    prior["mass_1"] = Triangular(mode=2.5, minimum=1, maximum=2.5, unit=msun)
    prior["mass_2"] = ConditionalUniform(
        condition_func=mass_condition_uniform,
        minimum=1,
        maximum=2.5,
        unit=msun,
    )
    prior["redshift"] = UniformSourceFrame(
        0, 0.15, name="redshift", cosmology=cosmology
    )
    spin_prior = uniform_spin()
    for key, value in spin_prior.items():
        prior[key] = value
    prior["a_1"] = Uniform(0, 0.4)
    prior["a_2"] = Uniform(0, 0.4)
    detector_frame_prior = False
    return prior, detector_frame_prior


def gaussian_masses(
    m1: float,
    m2: float,
    sigma: float = 2,
    cosmology: cosmo.Cosmology = DEFAULT_COSMOLOGY,
):
    """
    Construct a gaussian bilby prior for masses.

    Masses are defined in the source frame.

    Args:
        m1:
            Mean of the Gaussian distribution for mass 1
        m2:
            Mean of the Gaussian distribution for mass 2
        sigma:
            Standard deviation of the Gaussian distribution for both masses
        cosmology:
            An `astropy` cosmology, used to determine redshift sampling

    Returns:
        prior:
            `PriorDict` describing the binary black hole population
        detector_frame_prior:
            Boolean indicating which frame masses are defined in
    """
    prior = PriorDict(conversion_function=mass_constraints)
    prior["mass_1"] = Gaussian(name="mass_1", mu=m1, sigma=sigma)
    prior["mass_2"] = Gaussian(name="mass_2", mu=m2, sigma=sigma)
    prior["redshift"] = UniformSourceFrame(
        name="redshift", minimum=0, maximum=2, cosmology=cosmology
    )
    prior["dec"] = Cosine(name="dec")
    prior["ra"] = Uniform(
        name="ra", minimum=0, maximum=2 * np.pi, boundary="periodic"
    )

    detector_frame_prior = False
    return prior, detector_frame_prior


def log_normal_remnant_mass(
    m: float,
    sigma: float = 0.1,
    cosmology: cosmo.Cosmology = DEFAULT_COSMOLOGY,
) -> tuple[PriorDict, bool]:
    """
    Construct a log normal target population in remnant mass.

    The ringdown counterpart of the CBC log-normal mass target,
    `plots.core.gwtc3.logprob_mass_lognorm`. Used only to reweight a
    ringdown injection campaign to a target population; it is never
    sampled from to generate waveforms.

    Args:
        m:
            Median of the log normal distribution for source-frame remnant
            mass, in solar masses. This is the median, not the arithmetic
            mean.
        sigma:
            Standard deviation of log remnant mass. Dimensionless; not a
            width in solar masses.
        cosmology:
            Accepted for signature symmetry with the other priors here. The
            target carries no redshift term: redshift enters the weight
            through the ratio in `plots.core.ringdown_stats`, and the
            volume bound comes from the source prior.

    Returns:
        prior:
            `PriorDict` with the single key `remnant_mass_source`.
        detector_frame_prior:
            `False` — the key is a source-frame mass, as in
            `end_o3_ratesandpops`.
    """
    prior = PriorDict()
    prior["remnant_mass_source"] = LogNormal(
        name="remnant_mass_source", mu=np.log(m), sigma=sigma
    )
    detector_frame_prior = False
    return prior, detector_frame_prior


def ringdown_prior(
    cosmology: cosmo.Cosmology = DEFAULT_COSMOLOGY,
) -> tuple[PriorDict, bool]:
    """
    Define a Bilby `PriorDict` for ml4gw ringdown waveforms.

    Frequency and distance are specified in Hz and Mpc, respectively. All
    waveform parameters are defined in the detector frame. Sky location and
    polarization parameters are included for projecting the generated plus
    and cross polarizations onto a detector network.

    Args:
        cosmology:
            An `astropy` cosmology used to sample luminosity distance uniformly
            in comoving volume.

    Returns:
        prior:
            `PriorDict` containing the parameters expected by
            `ml4gw.waveforms.Ringdown`, along with the sky location and
            polarization parameters needed for detector projection.
        detector_frame_prior:
            A boolean indicating that the waveform parameters are defined in
            the detector frame.
    """
    prior = PriorDict()

    # Parameters consumed directly by ml4gw.waveforms.Ringdown
    #
    # Q in [2, 20] is remnant spin 0 to 0.994, since ml4gw takes the spin as
    # 1 - (2 / Q) ** (20 / 9). The 40 Hz floor keeps low-spin remnants of
    # the default sensitive-volume targets (40-150 Msun) inside the prior.
    prior["frequency"] = LogUniform(40, 1000, unit="Hz")
    prior["quality"] = Uniform(2, 20)
    prior["epsilon"] = Uniform(0, 0.1)
    prior["phase"] = Uniform(0, 2 * np.pi, unit=rad)
    prior["inclination"] = Sine(unit=rad)
    # 20 Gpc is z ~ 2.4. With epsilon up to 0.1, heavy remnants stay above
    # SNR 8 in O4 past z ~ 2, and a sensitive volume can never exceed the
    # volume the injections were drawn from.
    prior["distance"] = UniformComovingVolume(
        100,
        20000,
        name="luminosity_distance",
        cosmology=cosmology,
        unit=mpc,
    )

    # Extrinsic parameters used to project polarizations onto detectors
    prior["dec"] = Cosine(unit=rad)
    prior["ra"] = Uniform(0, 2 * np.pi, unit=rad)
    prior["psi"] = Uniform(0, np.pi, unit=rad)

    detector_frame_prior = True
    return prior, detector_frame_prior
