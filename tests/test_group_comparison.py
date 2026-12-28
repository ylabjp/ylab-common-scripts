"""図に載せる群間比較の規則(ylabcommon.stat.group_comparison)。

規則は表のとおりに 1 つずつ確かめる。期待値は scipy と steel_test を直接呼んだ値で、
この関数の出力から写したものは無い。
"""

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from ylabcommon.reporting import StatRecord
from ylabcommon.stat.group_comparison import (
    MAX_TREATMENTS,
    P_SYMBOL,
    InfiniteValueError,
    compare_to_control,
    format_p_value,
)
from ylabcommon.stat.steel import steel_test

CTRL = [1.0, 2.0, 3.0, 4.0, 5.0]
A = [3.5, 4.5, 6.0, 7.0, 8.0]
B = [6.5, 7.5, 9.0, 10.0]


def test_two_groups_use_mann_whitney() -> None:
    (r,) = compare_to_control([CTRL, A], ["ctrl", "A"])

    expected = mannwhitneyu(CTRL, A, alternative="two-sided")
    assert (r.name, r.test, r.n) == ("ctrl_vs_A", "mannwhitneyu", (5, 5))
    assert (r.p, r.statistic) == (expected.pvalue, expected.statistic)
    assert (r.control, r.treatment, r.skipped) == (0, 1, None)


def test_three_groups_use_steel_against_the_first() -> None:
    results = compare_to_control([CTRL, A, B], ["ctrl", "A", "B"])

    expected = steel_test(CTRL, [A, B])
    assert [(r.name, r.test) for r in results] == [("ctrl_vs_A", "steel"), ("ctrl_vs_B", "steel")]
    assert [r.p for r in results] == list(expected["p_adj"])
    assert [r.statistic for r in results] == list(expected["t"])
    assert results[1].params == {"control": "ctrl", "adjusted": True}


@pytest.mark.parametrize("one", [[9.0], [9.0, float("nan")], [], None])
def test_a_treatment_below_two_is_left_out_and_said_so(one: list | None) -> None:
    left_out, tested = compare_to_control([CTRL, one, A], ["ctrl", "few", "A"])

    assert (left_out.name, left_out.test, left_out.p) == ("ctrl_vs_few", "none", None)
    assert "'few'" in (left_out.skipped or "") and "fewer than 2" in (left_out.skipped or "")
    # 残った 2 群は、初めから 2 群だったときと同じ検定になる
    assert (tested.test, tested.treatment) == ("mannwhitneyu", 2)
    assert tested.p == compare_to_control([CTRL, A], ["ctrl", "A"])[0].p


@pytest.mark.parametrize("control", [[1.0], []])
def test_without_a_control_the_treatments_are_not_compared(control: list) -> None:
    (r,) = compare_to_control([control, A, B], ["ctrl", "A", "B"])

    assert (r.name, r.p, r.treatment) == ("ctrl_vs_others", None, None)
    assert "control 'ctrl' has n = %d" % len(control) in (r.skipped or "")


@pytest.mark.parametrize(("groups", "n_testable"), [
    ([CTRL, [9.0]], 1), ([[1.0], CTRL], 1), ([CTRL], 1), ([[1.0], [2.0]], 0), ([], 0)])
def test_one_testable_group_is_no_comparison(groups: list, n_testable: int) -> None:
    (r,) = compare_to_control(groups, ["g%d" % i for i in range(len(groups))])

    assert (r.name, r.test, r.p) == ("(no comparison)", "none", None)
    assert r.skipped == "only %d group(s) with n >= 2" % n_testable


def test_identical_values_give_no_p() -> None:
    """scipy は P = 1.0 を返すが、統計量が定義できないので P とは扱わない。"""
    same = [2.0, 2.0, 2.0]
    assert mannwhitneyu(same, same).pvalue == 1.0

    (two,) = compare_to_control([same, same], ["ctrl", "A"])
    assert (two.test, two.p, two.skipped) == ("mannwhitneyu", None, "all values are identical")

    with np.testing.suppress_warnings() as warnings:    # 0/0 の警告を外へ出さない
        seen = warnings.record(RuntimeWarning)
        identical, differs = compare_to_control([same, same, A], ["ctrl", "A", "B"])
    assert not seen
    assert (identical.p, identical.skipped) == (None, "all values are identical")
    assert differs.p is not None and differs.p == steel_test(same, [same, A])["p_adj"].iloc[1]


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
@pytest.mark.parametrize("position", [0, 1])
def test_an_infinite_value_stops(bad: float, position: int) -> None:
    groups = [list(CTRL), list(A)]
    groups[position].append(bad)

    with pytest.raises(InfiniteValueError, match=r"'%s' has 1 infinite value\(s\) out of 6"
                       % ["ctrl", "A"][position]):
        compare_to_control(groups, ["ctrl", "A"])


def test_missing_values_are_not_counted() -> None:
    (r,) = compare_to_control([[*CTRL, float("nan")], A], ["ctrl", "A"])

    assert (r.n, r.p) == ((5, 5), mannwhitneyu(CTRL, A).pvalue)


def test_too_many_groups_are_not_tested() -> None:
    n = MAX_TREATMENTS + 2
    (r,) = compare_to_control([[i, i + 1.0] for i in range(n)], ["g%d" % i for i in range(n)])

    assert (r.name, r.test, r.p) == ("g0_vs_others", "steel", None)
    assert r.skipped == "13 treatment groups, more than 12"


def test_the_same_values_always_give_the_same_p() -> None:
    """4 群以上の Steel は数値積分に乱数を使う。種が固定で、グローバル乱数を動かさない。"""
    groups, labels = [CTRL, A, B, [0.5, 5.5, 9.5]], ["ctrl", "A", "B", "C"]
    np.random.seed(1)
    before = np.random.get_state()[2]
    first = compare_to_control(groups, labels)
    assert np.random.get_state()[2] == before

    np.random.seed(2)
    assert [r.p for r in compare_to_control(groups, labels)] == [r.p for r in first]


def test_steel_with_one_treatment_is_the_normal_approximation_of_mann_whitney() -> None:
    """処理群が 1 つなら、同順位を補正した正規近似の Mann-Whitney と同じになるはずである。"""
    tied = [2.0, 2.0, 3.0, 5.0, 8.0]
    expected = mannwhitneyu(CTRL, tied, method="asymptotic", use_continuity=False).pvalue

    assert steel_test(CTRL, [tied])["p_adj"].iloc[0] == pytest.approx(expected, abs=1e-8)


def test_the_record_is_what_the_manifest_takes() -> None:
    tested, left_out = compare_to_control([CTRL, A, [1.0]], ["ctrl", "A", "B"])

    assert StatRecord.coerce(tested.to_record()).to_dict()["n"] == [5, 5]
    assert left_out.to_record() == {
        "name": "ctrl_vs_B", "test": "none", "p": None, "n": [5, 1],
        "params": {"skipped": "'B' has n = 1, fewer than 2"}}


@pytest.mark.parametrize(("p", "expected"), [
    (0.5, " = 0.50"), (0.0123456, " = 0.012"), (0.00217, " = 0.0022"),
    (0.000123456, " = 0.00012"), (1.23456e-5, " = 1.2e-05"), (1.0, " = 1.0"), (0.0, " < 1e-10")])
def test_p_is_written_with_two_significant_digits(p: float, expected: str) -> None:
    assert format_p_value(p) == P_SYMBOL + expected


@pytest.mark.parametrize("p", [None, float("nan")])
def test_no_p_is_written_when_nothing_was_tested(p: float | None) -> None:
    assert format_p_value(p) == ""
