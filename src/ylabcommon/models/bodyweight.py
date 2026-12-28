# -*- coding: utf-8 -*-
"""体重のモデル: 標準成長曲線 → 個体の体重 → 給水制限という摂動 → 給水量(逆演算)。

給水制限の計算の**唯一の置き場**。behavior-config(Plan Editor / ``pe-cli`` / 週シート)と
behavior-analysis(体重の図)は、どちらもここを呼び、同じ式を自分で持たない
(SY・etani、2026-12-28、behavior-analysis#297 のレビュー)。

層(上から下へ、下は上を使う):

1. :class:`StandardGrowthCurve` — 日齢 × 性別の標準体重(behavior-config の
   ``controller-expdata/settings.yaml`` の ``standard_bw``)。**読めなければ止める**
2. :class:`BodyWeightModel` — 1 個体の体重。基準計量(``baseline_age`` / ``baseline_bw``)の
   時点での標準曲線との比を保って育ったときの体重が :meth:`~BodyWeightModel.free_feeding`
3. 摂動: 給水制限のもとで目指す体重 :meth:`~BodyWeightModel.restricted`
   (``free_feeding × water_restriction_ratio``)
4. 逆演算: 目指す体重にするために与える水
   * **従来の方法** :meth:`~BodyWeightModel.water_conventional` —
     ``restricted(当日の日齢) - bw_after + water_adjust``。Plan Editor・週シート・Airtable
     (移行元)と同じ値
   * **翌日の予測からの逆演算** :meth:`~BodyWeightModel.water_for_next_bw` —
     :meth:`~BodyWeightModel.predict_next_bw`(``bw_after + gain_per_ml × (水 - water_adjust)``)の
     逆。``gain_per_ml``(水 1 mL あたりの翌日の体重の戻り、g/mL)は個体・系統で変わりうる
     係数として持つ。既定の 1.0 は**従来の式が暗に置いている仮定**(体重 1 g = 水 1 mL)で、
     測った値ではない。1.0 なら当日の目標を渡したとき従来の方法と同じ値になる

``water_adjust`` は給水量の補正(mL)で、その日の値が無ければ計画の ``daily_evaporation_ml``
を使う(:func:`effective_water_adjust`)。``bw_before`` / ``bw_after`` は計画のモデル
(:class:`~ylabcommon.models.plan.PlanMouse`)が持つ実測値で、ここでは読むだけ。

将来の拡張(前日に与えた水、報酬の水、制限日数、系統など)は :class:`BodyWeightModel` の
入力と :meth:`~BodyWeightModel.predict_next_bw` に足す。いまの式は変えていない。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Mapping, Optional, Union

import yaml

if TYPE_CHECKING:
    from ylabcommon.models.plan import ExperimentPlan, ExperimentTrial, PlanMouse

#: 性別が空のときに使う列。behavior-config の計画・週シートが従来そうしてきた
#: (予測体重を計画・週シートと同じ値にするため)。
DEFAULT_SEX = "m"

#: 従来の式が暗に置いている、水 1 mL あたりの翌日の体重の戻り (g/mL)。測った値ではない。
CONVENTIONAL_GAIN_PER_ML = 1.0


@dataclass(frozen=True)
class StandardGrowthCurve:
    """日齢 × 性別の標準体重 (g)。``{日齢: {"m": g, "f": g}}``。"""

    table: Mapping[int, Mapping[str, Optional[float]]]

    @classmethod
    def from_settings(cls, settings_path: Union[str, Path]) -> "StandardGrowthCurve":
        """settings.yaml の ``standard_bw``(``postnatal_days`` / ``bw_g_male`` / ``bw_g_female``)。

        **読めなければ止める**(ファイルが無ければ ``FileNotFoundError``、行が無ければ
        ``ValueError``)。空の表で続けると予測が黙って空欄になり、空欄が「計算できない」なのか
        「表が無い」なのか区別できない(etani、2026-12-28)。
        """
        path = Path(settings_path)
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        table: Dict[int, Dict[str, Optional[float]]] = {}
        for row in (data.get("standard_bw") if isinstance(data, dict) else None) or []:
            if isinstance(row, dict) and isinstance(row.get("postnatal_days"), int):
                table[row["postnatal_days"]] = {"m": row.get("bw_g_male"),
                                                "f": row.get("bw_g_female")}
        if not table:
            raise ValueError(f"no standard_bw rows in {path}")
        return cls(table)

    def std_bw(self, age: Optional[int], sex: Optional[str]) -> Optional[float]:
        """日齢・性別の標準体重 (g)。日齢が無い・表に無い・値が数でなければ None。

        性別が空なら :data:`DEFAULT_SEX` の列。
        """
        if age is None:
            return None
        row = self.table.get(int(age))
        if not row:
            return None
        v = row.get((sex or "").strip().lower() or DEFAULT_SEX)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True)
class BodyWeightModel:
    """1 個体の体重のモデル。基準計量と標準成長曲線から、制限の無い体重・制限下の目標・
    給水量を出す。"""

    curve: StandardGrowthCurve
    baseline_age: Optional[int]
    baseline_bw: Optional[float]
    sex: Optional[str]
    #: 水 1 mL あたりの翌日の体重の戻り (g/mL)。:meth:`predict_next_bw` と
    #: :meth:`water_for_next_bw` だけが使う(従来の方法は使わない)。
    gain_per_ml: float = CONVENTIONAL_GAIN_PER_ML

    @classmethod
    def for_mouse(cls, mouse: "PlanMouse", curve: StandardGrowthCurve,
                  gain_per_ml: float = CONVENTIONAL_GAIN_PER_ML) -> "BodyWeightModel":
        return cls(curve, mouse.baseline_age, mouse.baseline_bw, mouse.sex, gain_per_ml)

    # --- 2. 制限の無い体重
    def free_feeding(self, age: Optional[int]) -> Optional[float]:
        """予測自由摂取体重 = ``baseline_bw / std_bw(baseline_age) × std_bw(age)``。"""
        if self.baseline_age is None or self.baseline_bw is None:
            return None
        base = self.curve.std_bw(self.baseline_age, self.sex)
        now = self.curve.std_bw(age, self.sex)
        if not base or now is None:
            return None
        return self.baseline_bw / base * now

    # --- 3. 摂動(給水制限)
    def restricted(self, age: Optional[int], ratio: Optional[float]) -> Optional[float]:
        """給水制限のもとで目指す体重 = ``free_feeding(age) × ratio``。"""
        free = self.free_feeding(age)
        if free is None or ratio is None:
            return None
        return free * ratio

    # --- 4. 逆演算(給水量)
    def water_conventional(self, age: Optional[int], ratio: Optional[float],
                           bw_after: Optional[float],
                           water_adjust: Optional[float]) -> Optional[float]:
        """従来の給水量 = ``restricted(age, ratio) - bw_after + water_adjust`` (mL)。"""
        return water_ml(self.restricted(age, ratio), bw_after, water_adjust)

    def predict_next_bw(self, bw_after: float, water: float,
                        water_adjust: Optional[float]) -> float:
        """翌日の体重の予測 = ``bw_after + gain_per_ml × (water - water_adjust)``。"""
        return bw_after + self.gain_per_ml * (water - (water_adjust or 0.0))

    def water_for_next_bw(self, target_next: Optional[float], bw_after: Optional[float],
                          water_adjust: Optional[float]) -> Optional[float]:
        """翌日を ``target_next`` にする給水量 (mL)。:meth:`predict_next_bw` の逆。"""
        if target_next is None or bw_after is None:
            return None
        return (target_next - bw_after) / self.gain_per_ml + (water_adjust or 0.0)


def water_ml(target_bw: Optional[float], bw_after: Optional[float],
             water_adjust: Optional[float]) -> Optional[float]:
    """従来の給水量の式 ``target_bw - bw_after + water_adjust`` (mL)。どちらかが無ければ None。"""
    if target_bw is None or bw_after is None:
        return None
    return target_bw - bw_after + (water_adjust or 0.0)


def effective_water_adjust(recorded: Optional[float],
                           evaporation: Optional[float]) -> Optional[float]:
    """その日に効く ``water_adjust``: 記録があればそれ、無ければ計画の ``daily_evaporation_ml``。"""
    return recorded if recorded is not None else evaporation


@dataclass(frozen=True)
class BodyWeightDay:
    """1 個体 × 1 日の体重と給水量。値の無いところは None。"""

    day: int
    age: Optional[int]
    std_bw: Optional[float]
    free_feeding_bw: Optional[float]
    target_bw: Optional[float]
    bw_before: Optional[float]
    bw_after: Optional[float]
    #: その日に効く補正(記録が無ければ計画の ``daily_evaporation_ml``)
    water_adjust: Optional[float]
    #: 従来の方法の給水量(:meth:`BodyWeightModel.water_conventional`)
    water: Optional[float]


def bodyweight_values(mouse: "PlanMouse", day: int, model: BodyWeightModel,
                      ratio: Optional[float], evaporation: Optional[float]) -> BodyWeightDay:
    """1 日分の値。制限比と蒸発量を引数で受ける(Plan Editor が保存前の入力欄の値で
    計算するため)。計画の値で計算するなら :func:`bodyweight_day`。

    日齢は ``PlanMouse.age_on(day)``(基準計量の日からの日数)。
    """
    label = f"day{day}"
    age = mouse.age_on(day)
    target = model.restricted(age, ratio)
    bw_after = mouse.bw_after.get(label)
    wa = effective_water_adjust(mouse.water_adjust.get(label), evaporation)
    return BodyWeightDay(
        day=day, age=age, std_bw=model.curve.std_bw(age, mouse.sex),
        free_feeding_bw=model.free_feeding(age), target_bw=target,
        bw_before=mouse.bw_before.get(label), bw_after=bw_after,
        water_adjust=wa, water=water_ml(target, bw_after, wa))


def bodyweight_day(plan: "ExperimentPlan", mouse: "PlanMouse", day: int,
                   model: BodyWeightModel) -> BodyWeightDay:
    """1 日分の値。制限比と蒸発量は計画の ``water_restriction_ratio`` / ``daily_evaporation_ml``。"""
    return bodyweight_values(mouse, day, model, plan.water_restriction_ratio,
                             plan.daily_evaporation_ml)


def bodyweight_days(plan: "ExperimentPlan", trial: "ExperimentTrial", mouse: "PlanMouse",
                    curve: StandardGrowthCurve,
                    days: Optional[Iterable[int]] = None) -> List[BodyWeightDay]:
    """1 個体の日ごとの値。``days`` を省けば trial の全 day(``resolve_trial`` の順)。"""
    model = BodyWeightModel.for_mouse(mouse, curve)
    if days is None:
        days = [r.day for r in plan.resolve_trial(trial)]
    return [bodyweight_day(plan, mouse, d, model) for d in days]
