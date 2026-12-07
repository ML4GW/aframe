import h5py
import pytest
from ledger.families import FAMILIES, read_waveform_type
from ledger.injections import waveform_class_factory


@pytest.mark.parametrize("name", ["cbc", "ringdown"])
def test_each_family_class_carries_its_waveform_type(name):
    family = FAMILIES[name]
    classes = [
        family.polarizations,
        family.waveforms,
        family.responses,
        family.recovered,
    ]
    # Also check the classes that have one waveform field per detector.
    # Validation and inference use those.
    classes += [
        waveform_class_factory(["H1", "L1"], cls, "IfoSet")
        for cls in (family.waveforms, family.responses)
    ]
    for cls in classes:
        assert cls().waveform_type == name
        # Ledger.aggregate reads this default from the class itself
        assert cls.waveform_type == name


def test_read_waveform_type(tmp_path):
    # a set with no rows still stores its family in the file
    fname = tmp_path / "foreground.hdf5"
    FAMILIES["ringdown"].recovered().write(fname)
    assert read_waveform_type(fname) == "ringdown"

    # a file without the attribute is an old CBC file
    with h5py.File(fname, "a") as f:
        del f.attrs["waveform_type"]
    assert read_waveform_type(fname) == "cbc"
