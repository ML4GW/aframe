from types import SimpleNamespace

from infer.cli import _batches, _waveform_type
from ledger.families import FAMILIES


def test_batches_start_a_new_batch_when_full_or_at_a_file_change():
    a, b = {"fname": "a.hdf5"}, {"fname": "b.hdf5"}
    branches = {"0": a, "1": a, "2": a, "3": b}

    batches = _batches(branches, shifts_per_batch=2)

    assert batches == [[("0", a), ("1", a)], [("2", a)], [("3", b)]]


def test_batch_size_counts_from_each_file_change():
    a, b = {"fname": "a.hdf5"}, {"fname": "b.hdf5"}
    branches = {"0": a, "1": b, "2": b, "3": b}

    batches = _batches(branches, shifts_per_batch=2)

    # Cutting every 2 branches of the group would give [b], [b, b]
    assert batches == [[("0", a)], [("1", b), ("2", b)], [("3", b)]]


def test_group_waveform_type_comes_from_its_waveform_files(tmp_path):
    fname = tmp_path / "waveforms.hdf5"
    FAMILIES["ringdown"].responses().write(fname)

    cfg = SimpleNamespace(waveforms=[str(fname)])
    assert _waveform_type(cfg) == "ringdown"
    # a group with only background branches has no waveform files
    assert _waveform_type(SimpleNamespace(waveforms=[])) == "cbc"
