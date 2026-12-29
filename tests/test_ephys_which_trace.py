"""Which train and which channel the reader hands back.

The existing tests check the shape of what comes out, so the reader could return
train 0 for every index, or the last channel instead of the first, and stay green.
What comes out of here is the trace a person looks at and the trace the detection
counts, so it has to be the one that was asked for.
"""
from __future__ import annotations

import numpy as np
import pytest

from ylabcommon.ephys.raw_trace import RawRecording
from ylabcommon.ephys.recording import TraceSelection, trace_of


@pytest.fixture
def recording(tmp_path):
    """Three trains of four samples, on two channels.

    Every sample says where it came from: channel 0 holds 0..11 and channel 1 the
    same plus 100, so a wrong train shows as a wrong offset and a wrong channel as
    a value a hundred too high.
    """
    import h5py

    path = tmp_path / "cell-1-exp-1.h5"
    first = np.arange(12, dtype="float64")
    with h5py.File(path, "w") as f:
        g = f.create_group("train_param_000")
        g["data"] = np.stack([first, first + 100.0])
        p = g.create_group("param")
        p["sampling_rate_in_kHz"] = 20.0
        p["train_sample_number"] = 4
        p["train_train_number"] = 3
    return RawRecording.open(path)


def test_the_file_is_read_as_three_trains_of_four(recording) -> None:
    assert (recording.n_trains, recording.samples_per_train) == (3, 4)


@pytest.mark.parametrize(("train", "expected"), [
    (0, [0.0, 1.0, 2.0, 3.0]),
    (1, [4.0, 5.0, 6.0, 7.0]),
    (2, [8.0, 9.0, 10.0, 11.0]),
])
def test_the_train_asked_for_is_the_train_returned(recording, train: int, expected: list) -> None:
    assert list(recording.values(train)) == expected


def test_the_channel_read_is_the_first_one(recording) -> None:
    """Channel 1 would be the same samples plus 100."""
    assert list(recording.values()) == list(range(12))


def test_a_train_that_is_not_there_is_refused(recording) -> None:
    """Silently giving back another train would put a different cell in the figure."""
    with pytest.raises(ValueError, match="No train 3"):
        recording.values(3)


def test_a_selection_reaches_the_same_train(recording) -> None:
    assert list(trace_of(recording, TraceSelection(train_idx=1))) == [4.0, 5.0, 6.0, 7.0]


def test_the_average_of_the_trains_is_their_average(recording) -> None:
    """0,1,2,3 / 4,5,6,7 / 8,9,10,11 average to 4,5,6,7."""
    assert list(trace_of(recording, TraceSelection(average_trains=True))) == [4.0, 5.0, 6.0, 7.0]
