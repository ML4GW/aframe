import numpy as np
from astropy.cosmology import Cosmology
from ledger.events import RecoveredInjectionSet
from ledger.injections import InjectionParameterSet
from scipy.stats import gaussian_kde
from utils.cosmology import DEFAULT_COSMOLOGY, log_dNdz


class ForegroundModel:
    """
    Base class for foreground models.

    Subclasses should implement the `fit` and `__call__` methods.

    Args:
        foreground:
            RecoveredInjectionSet object corresponding to an
            injection campaign
        rejected:
            InjectionParameterSet object corresponding to signals
            that were simulated but rejected due to low SNR
        astro_event_rate:
            The rate density of events for the relevent population,
            at redshift `rate_redshift`. Expected units are events
            per year per cubic gigaparsec
        cosmology:
            The cosmology to use when calculating the injected volume
        rate_index:
            Power-law index of the rate density in (1 + z): the rate
            density at redshift z is `astro_event_rate` times
            `((1 + z) / (1 + rate_redshift)) ** rate_index`. The
            default of 0 is a rate density that is constant in redshift
        rate_redshift:
            The redshift at which `astro_event_rate` is quoted
    """

    def __init__(
        self,
        foreground: RecoveredInjectionSet,
        rejected: InjectionParameterSet,
        astro_event_rate: float,
        cosmology: Cosmology = DEFAULT_COSMOLOGY,
        rate_index: float = 0.0,
        rate_redshift: float = 0.0,
    ):
        self.cosmology = cosmology
        self.rejected = rejected
        self.astro_event_rate = astro_event_rate
        self.rate_index = rate_index
        self.rate_redshift = rate_redshift

        accepted_weights = self.get_weights(foreground)
        rejected_weights = self.get_weights(rejected)

        # Weights are in Gpc^3, defined as (dVc/dz / (1 + z)) / p(z). The mean
        # of the weights is then the integral over w * p(z) dz, which gives
        # the injected volume.
        self.injected_volume = np.mean(
            np.concatenate([accepted_weights, rejected_weights])
        )

        # Any injections that were not recovered (i.e., were not within the
        # specified recovery window) have a detection statistic of -inf
        recovered = np.isfinite(foreground.detection_statistic)
        self.foreground = foreground[recovered]
        self.weights = accepted_weights[recovered]
        self.accepted_fraction = self.weights.sum() / (
            accepted_weights.sum() + rejected_weights.sum()
        )
        self.fit()

    @property
    def scale_factor(self):
        """Scale factor to convert from rate density to count rate"""
        return (
            self.astro_event_rate
            * self.injected_volume
            * self.accepted_fraction
        )

    def get_weights(self, injections: InjectionParameterSet) -> np.ndarray:
        """
        Weights that reweight injections from the redshift density they
        were drawn with to the target redshift distribution, in Gpc^3.
        """
        z = injections.redshift
        log_target = log_dNdz(
            z,
            self.cosmology,
            rate_index=self.rate_index,
            rate_redshift=self.rate_redshift,
        )
        log_source = injections.log_pdf_redshift
        return np.exp(log_target - log_source)

    def fit(self):
        """
        Fit the foreground model to the data
        """
        raise NotImplementedError

    def __call__(self, stats):
        """
        Defines how to evaluate the foreground model density
        at the given detection statistic
        """
        raise NotImplementedError


class KdeForeground(ForegroundModel):
    """
    Foreground model that uses a KDE to model the detection statistic
    """

    def fit(self):
        self.kde = gaussian_kde(
            self.foreground.detection_statistic, weights=self.weights
        )

    def __call__(self, stats: float | np.ndarray) -> float | np.ndarray:
        """
        Evaluate the foreground model density at the given detection statistics

        Args:
            stats: Detection statistic(s) at which to evaluate the
                foreground model

        Returns:
            Foreground model density evaluated at the input
            detection statistic(s)
        """
        density = self.kde(stats)
        if isinstance(stats, (float, int)):
            density = density.item()
        return self.scale_factor * density
