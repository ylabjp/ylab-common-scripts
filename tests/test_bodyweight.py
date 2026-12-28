# -*- coding: utf-8 -*-
"""ylabcommon.models.bodyweight の単体テスト。

期待値は式からの手計算。従来の式は behavior-config ``src/plan_ops.py`` の
``predict_free_bw`` / ``water_ml`` / ``mouse_timeline``(2026-12-28 時点)と同じ:
予測 = baseline_bw / std(基準日齢) × std(当日齢)、目標 = 予測 × water_restriction_ratio、
給水量 = 目標 - bw_after + (その日の water_adjust、無ければ daily_evaporation_ml、それも無ければ 0)。
"""
from __future__ import annotations

import os
import sys
import textwrap

import pytest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from ylabcommon.models.bodyweight import (  # noqa: E402
    BodyWeightModel,
    StandardGrowthCurve,
    bodyweight_day,
    bodyweight_days,
    bodyweight_values,
    effective_water_adjust,
    water_ml,
)
from ylabcommon.models.plan import (  # noqa: E402
    ExperimentPlan,
    ExperimentTrial,
    Period,
    PlanDay,
    PlanMouse,
    ProgramStep,
)

# 日齢 a の標準体重: 雄 = 20 + (a - 40) * 0.1、雌 = 18 + (a - 40) * 0.1
_TABLE = {a: {"m": round(20 + (a - 40) * 0.1, 1), "f": round(18 + (a - 40) * 0.1, 1)}
          for a in range(30, 60)}
CURVE = StandardGrowthCurve(_TABLE)


def _mouse(**kw):
    base = dict(mouse_id="B1", sex="m", baseline_day=-2, baseline_age=40, baseline_bw=20.0)
    base.update(kw)
    return PlanMouse(**base)


def _plan(mouse, evaporation=0.3):
    trial = ExperimentTrial(
        name="prj-STR-99-1", period=Period(start="2026-09-01"),
        days=[PlanDay(day=-2, skip=True), PlanDay(day=1), PlanDay(day=2)], mice=[mouse])
    plan = ExperimentPlan(bodyweight_management=True, water_restriction_ratio=0.85,
                          daily_evaporation_ml=evaporation,
                          program=[ProgramStep(phase="4"), ProgramStep(phase="4")],
                          trials=[trial])
    return plan, trial


# --- 1. 標準成長曲線 ---------------------------------------------------------

def test_curve_from_settings(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(textwrap.dedent("""\
        standard_bw:
        - {postnatal_days: 40, bw_g_male: 19.0, bw_g_female: 16.1}
        - {postnatal_days: 41, bw_g_male: 19.1, bw_g_female: null}
        """), encoding="utf-8")
    c = StandardGrowthCurve.from_settings(p)
    assert c.std_bw(40, "f") == pytest.approx(16.1)
    assert c.std_bw(41, "f") is None
    assert c.std_bw(42, "m") is None and c.std_bw(None, "m") is None


def test_curve_stops_when_the_table_cannot_be_read(tmp_path):
    with pytest.raises(FileNotFoundError):
        StandardGrowthCurve.from_settings(tmp_path / "missing.yaml")
    (tmp_path / "empty.yaml").write_text("users: [a]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no standard_bw"):
        StandardGrowthCurve.from_settings(tmp_path / "empty.yaml")


def test_empty_sex_uses_the_male_column():
    assert CURVE.std_bw(40, "") == pytest.approx(20.0)
    assert CURVE.std_bw(40, " F ") == pytest.approx(18.0)


# --- 2〜4. 個体のモデル ------------------------------------------------------

def test_free_feeding_restricted_and_conventional_water():
    m = BodyWeightModel(CURVE, baseline_age=40, baseline_bw=20.0, sex="m")
    # 日齢 43 -> std 20.3、基準 std 20.0
    assert m.free_feeding(43) == pytest.approx(20.0 / 20.0 * 20.3)
    assert m.restricted(43, 0.85) == pytest.approx(20.3 * 0.85)
    assert m.water_conventional(43, 0.85, 17.0, 0.3) == pytest.approx(20.3 * 0.85 - 17.0 + 0.3)
    assert m.restricted(43, None) is None
    assert BodyWeightModel(CURVE, None, 20.0, "m").free_feeding(43) is None


def test_next_day_inverse_matches_the_conventional_water_at_gain_one():
    m = BodyWeightModel(CURVE, 40, 20.0, "m")
    target = m.restricted(43, 0.85)
    assert m.water_for_next_bw(target, 17.0, 0.3) == pytest.approx(
        m.water_conventional(43, 0.85, 17.0, 0.3))


def test_predict_and_inverse_are_inverse_for_any_gain():
    m = BodyWeightModel(CURVE, 40, 20.0, "m", gain_per_ml=0.8)
    w = m.water_for_next_bw(18.0, 17.0, 0.3)
    assert w == pytest.approx((18.0 - 17.0) / 0.8 + 0.3)
    assert m.predict_next_bw(17.0, w, 0.3) == pytest.approx(18.0)


def test_water_ml_needs_target_and_bw_after():
    assert water_ml(None, 17.0, 0.3) is None and water_ml(17.0, None, 0.3) is None
    assert water_ml(17.0, 16.0, None) == pytest.approx(1.0)


# --- 計画からの組み立て -------------------------------------------------------

def test_bodyweight_day_from_the_plan():
    mouse = _mouse(bw_before={"day1": 17.5}, bw_after={"day1": 17.0, "day2": 17.2},
                   water_adjust={"day2": 1.0})
    plan, _ = _plan(mouse)
    m = BodyWeightModel.for_mouse(mouse, CURVE)
    d1 = bodyweight_day(plan, mouse, 1, m)
    assert d1.age == 43 and d1.std_bw == pytest.approx(20.3)
    assert d1.target_bw == pytest.approx(20.3 * 0.85)
    assert d1.water_adjust == pytest.approx(0.3)          # 記録が無い -> daily_evaporation_ml
    assert d1.water == pytest.approx(20.3 * 0.85 - 17.0 + 0.3)
    assert d1.bw_before == pytest.approx(17.5)
    d2 = bodyweight_day(plan, mouse, 2, m)
    assert d2.water_adjust == pytest.approx(1.0)          # 記録があればそれ
    assert d2.water == pytest.approx(20.4 * 0.85 - 17.2 + 1.0)


def test_no_evaporation_and_no_adjust_counts_as_zero():
    mouse = _mouse(bw_after={"day1": 17.0})
    plan, _ = _plan(mouse, evaporation=None)
    d1 = bodyweight_day(plan, mouse, 1, BodyWeightModel.for_mouse(mouse, CURVE))
    assert d1.water_adjust is None
    assert d1.water == pytest.approx(20.3 * 0.85 - 17.0)


def test_bodyweight_days_follow_the_trial_unless_given():
    mouse = _mouse()
    plan, trial = _plan(mouse)
    assert [d.day for d in bodyweight_days(plan, trial, mouse, CURVE)] == [-2, 1, 2]
    assert [d.day for d in bodyweight_days(plan, trial, mouse, CURVE, days=[1])] == [1]


def test_values_take_the_ratio_and_evaporation_as_given():
    """Plan Editor は保存前の入力欄の値で計算する。計画の値ではなく、渡した値が効く。"""
    mouse = _mouse(bw_after={"day1": 17.0})
    m = BodyWeightModel.for_mouse(mouse, CURVE)
    d = bodyweight_values(mouse, 1, m, ratio=0.9, evaporation=0.5)
    assert d.target_bw == pytest.approx(20.3 * 0.9)
    assert d.water == pytest.approx(20.3 * 0.9 - 17.0 + 0.5)


def test_effective_water_adjust():
    assert effective_water_adjust(1.0, 0.3) == 1.0
    assert effective_water_adjust(None, 0.3) == 0.3
    assert effective_water_adjust(None, None) is None
