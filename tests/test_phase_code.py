"""phase_code is the one spelling of a phase in a record name, for writing and for reading."""

import pytest

from ylabcommon.models.plan import format_day_code, phase_code


@pytest.mark.parametrize("raw, want", [
    ("4", "04"), ("04", "04"), ("004", "04"), ("10", "10"),   # a number: two digits
    ("5-1", "5-1"), ("test", "test"), ("", ""),                # anything else as written
    (" 4 ", "04"),
])
def test_the_spelling_of_a_phase(raw, want):
    assert phase_code(raw) == want


@pytest.mark.parametrize("raw", ["4", "04", "5-1", "test"])
def test_it_is_idempotent(raw):
    assert phase_code(phase_code(raw)) == phase_code(raw)


def test_a_name_from_before_and_after_the_change_read_back_alike():
    """day12 of 2026-08 says phase4, day40 of 2026-10 says phase04: the same phase."""
    assert phase_code("4") == phase_code("04")


def test_format_day_code_writes_what_phase_code_says():
    assert format_day_code(1, "4", 3) == "day01-phase%sS03" % phase_code("4") == "day01-phase04S03"
