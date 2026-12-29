"""A recording opens even when its parameters hold a pattern, not a number.

`slice_controller.save_data` writes the stimulus patterns as arrays
(`ap_trigger_array`, `stim_trigger_array`). Reading a parameter as a single value
turned that into `ValueError: can only convert an array of size 1 to a Python
scalar`, so the viewer showed an empty graph and `scli info` exited 1 — for 96 of
the 113 live ini of slice-controller, from 2026-09-20.
"""
from __future__ import annotations

import numpy as np
import pytest

from ylabcommon.ephys.raw_trace import RawRecording

PATTERN = np.array([0.0, 1.0, 0.0, 1.0, 0.0] * 5 + [1.0, 0.0], dtype="float64")   # 27, as the live ini


@pytest.fixture
def recording(tmp_path):
    """An acquisition h5 of the shape `save_data` writes."""
    import h5py

    def write(**param):
        path = tmp_path / "cell-1-exp-1.h5"
        with h5py.File(path, "w") as f:
            g = f.create_group("train_param_000")
            g["data"] = np.arange(8, dtype="float64").reshape(1, 8)
            p = g.create_group("param")
            p["sampling_rate_in_kHz"] = 20.0
            p["train_sample_number"] = 4
            for k, v in param.items():
                p[k] = v
        return path
    return write


def test_a_recording_whose_pattern_has_many_elements_opens(recording) -> None:
    r = RawRecording.open(recording(ap_trigger_array=PATTERN, stim_trigger_array=PATTERN))

    assert r.n_trains == 2
    assert np.array_equal(r.values(1), [4.0, 5.0, 6.0, 7.0])


def test_the_pattern_comes_back_as_it_was_written(recording) -> None:
    """Folded into one number it would be a different stimulus."""
    r = RawRecording.open(recording(ap_trigger_array=PATTERN))

    assert np.array_equal(r.param["ap_trigger_array"], PATTERN)


def test_a_pattern_of_one_element_still_reads_as_a_number(recording) -> None:
    """The 17 ini that have one element must keep behaving as they did."""
    r = RawRecording.open(recording(ap_trigger_array=np.array([1.0])))

    assert r.param["ap_trigger_array"] == 1.0
    assert not isinstance(r.param["ap_trigger_array"], np.ndarray)


def test_the_numbers_the_reader_itself_uses_are_still_numbers(recording) -> None:
    r = RawRecording.open(recording(ap_trigger_array=PATTERN))

    assert r.sampling_rate_khz == 20.0
    assert r.samples_per_train == 4


def test_a_text_parameter_still_comes_back_as_text(recording) -> None:
    """h5py writes str as variable-length UTF-8; read back carelessly it is b'...'."""
    r = RawRecording.open(recording(ini_name="mEPSC.ini"))

    assert r.param["ini_name"] == "mEPSC.ini"
