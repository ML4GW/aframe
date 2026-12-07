import numpy as np
from ledger.events import EventSet
from scipy.ndimage import maximum_filter1d
from utils.streaming import StreamOutputs


class Postprocessor:
    def __init__(
        self,
        t0: float,
        shifts: list[float],
        asd_length: float,
        fduration: float,
        inference_sampling_rate: float,
        integration_window_length: float,
        cluster_window_length: float,
    ) -> None:
        """
        Postprocessor object for converting timeseries
        of inference outputs into a set of events.

        Args:
            t0:
                GPS time of the start of the data segment
            shifts:
                Time shifts to applied to each interferometer
            asd_length:
                Length of the ASD data used in inference in seconds
            fduration:
                Duration of the whitening filter used in seconds
            inference_sampling_rate:
                Rate at which inference was performed
            integration_window_length:
                Length of the integration window in seconds
            cluster_window_length:
                Length of the clustering window in seconds
        """

        self.stream_outputs = StreamOutputs(
            inference_sampling_rate,
            fduration,
            integration_window_length,
            asd_length,
        )
        self.shifts = shifts

        # timestamp of the first output kept after dropping the burn-in
        self.t0 = self.stream_outputs.timestamp(
            t0, self.stream_outputs.burn_in_size
        )
        self.cluster_window_size = int(
            inference_sampling_rate * cluster_window_length
        )

    def cluster(self, y: np.ndarray) -> EventSet:
        """Keep the outputs that are the loudest within half a cluster
        window on either side."""
        # Each event is the largest output within half a cluster window
        # on either side of it. The array is padded with -inf.
        half = self.cluster_window_size // 2
        peaks = maximum_filter1d(
            y, size=2 * half + 1, mode="constant", cval=-np.inf
        )
        candidates = np.flatnonzero(y == peaks)

        keep = []
        for i in candidates:
            # Don't keep any candidates within half a window of each other,
            # which are necessarily equal. Only the earliest candidate is kept.
            if keep and i - keep[-1] <= half:
                continue
            keep.append(i)

        # record all this info and some
        # metadata into a ledger object
        idx = np.array(keep, dtype=int)
        Tb = len(y) / self.stream_outputs.inference_sampling_rate
        events = y[idx]
        times = self.t0 + idx / self.stream_outputs.inference_sampling_rate
        shifts = np.ones((len(events), len(self.shifts))) * self.shifts
        return EventSet(events, times, shifts, Tb)

    def __call__(self, y: np.ndarray | None = None) -> EventSet:
        # in the case where we didn't perform
        # injections on this shift
        # just return an empty event set
        if y is None:
            return EventSet()
        burn_in = self.stream_outputs.burn_in_size
        y = self.stream_outputs.integrate(y[burn_in:], first_output=burn_in)
        return self.cluster(y)
