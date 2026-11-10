import numpy as np
import pytest
from infer.postprocess import Postprocessor


def test_postprocessor():
    postprocessor = Postprocessor(
        t0=0.0,
        shifts=[0.1, 0.2, 0.3],
        asd_length=10.0,
        fduration=1.0,
        inference_sampling_rate=100.0,
        integration_window_length=0.5,
        cluster_window_length=0.2,
    )
    assert postprocessor.t0 == 9.01


def test_postprocessor_times():
    postprocessor = Postprocessor(
        t0=100.0,
        shifts=[0.0, 1.0],
        asd_length=2.0,
        fduration=1.0,
        inference_sampling_rate=4.0,
        integration_window_length=1.5,
        cluster_window_length=2.0,
    )
    y = {}
    y['detection_statistic'] = np.zeros(200)
    y['detection_statistic'][40] = 10.0
    events = postprocessor(y)
    loudest = events.detection_time[np.argmax(events.detection_statistic)]
    # available at 100 + 41 / 4, timestamped 0.5 + 1.5 earlier
    assert loudest == 108.25


@pytest.fixture
def postprocessor():
    return Postprocessor(
        t0=-1.0,
        shifts=[0, 1],
        asd_length=0.0,
        fduration=0.0,
        inference_sampling_rate=1.0,
        integration_window_length=0.0,
        cluster_window_length=4.0,
    )


def test_cluster_keeps_one_event_for_a_long_tail(postprocessor):
    y = np.array([1, 5, 4, 3, 2, 1, 0])
    stats = postprocessor.cluster(y).detection_statistic
    assert all(stats == [5])


def test_cluster_drops_quieter_peak_within_window(postprocessor):
    y = np.array([0, 5, 0, 3, 0, 0, 0, 4, 0])
    stats = postprocessor.cluster(y).detection_statistic
    assert all(stats == [5, 4])


def test_cluster_keeps_first_of_equal_samples(postprocessor):
    y = np.array([0, 3, 3, 3, 0])
    times = postprocessor.cluster(y).detection_time
    assert all(times == [1])


def test_cluster_handles_series_shorter_than_window(postprocessor):
    y = np.array([1, 3, 2])
    events = postprocessor.cluster(y)
    times = events.detection_time
    assert all(times == [1])
    assert events.Tb == 3
