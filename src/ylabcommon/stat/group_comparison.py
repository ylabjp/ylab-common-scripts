"""図に載せる群間比較の規則。**検定の選び方・除き方・P の書き方は、ここだけで決める。**

個体値の並び(群ごとに 1 本)を渡すと、先頭の群を対照として比べた結果を返す。解析
パイプラインは、自分のデータから群を取り出してここへ渡し、返った結果を描いて記録する。
パイプライン側で検定を選び直したり、群を先に落としたりしない——同じ値の表から、
どのパイプラインで描いても同じ P が出るようにするため。

規則:

========================================  ============================================
場合                                      扱い
========================================  ============================================
比べられる群が 2 つ                       Mann-Whitney U 検定(両側)
比べられる群が 3 つ以上                   Steel 検定(先頭の群が対照。多重性を調整した P)
処理群の n が 2 未満                      その群を外して残りで検定し、外した理由を残す
対照群の n が 2 未満                      検定しない(処理群どうしは比べない)
比べる 2 群の値がすべて同じ               P を出さない(検定統計量が定義できない)
値に無限大がある                          止める(:class:`InfiniteValueError`)
処理群が :data:`MAX_TREATMENTS` を超える  検定しない(計算量が群の数に対して急に増える)
========================================  ============================================

``NaN`` は欠測として除いてから n を数える。無限大は計算の異常(0 での割り算など)で出る値なので、
除きも残しもしない。

検定できなかった比較も、P の無い 1 件として理由つきで返す。返さないと「検定していない」と
「差が無かった」を、図からも記録からも区別できない。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu

from ylabcommon.stat.steel import steel_test

#: 検定に使う群の最小の n。n = 1 では、相手が 8 例なら値がどれだけ離れていても
#: P は 2/9 = 0.22 より小さくならず、検定が何も言えない。
MIN_N = 2

#: Steel 検定の処理群の上限。``steel_test`` は処理群の数を次元とする多変量正規分布の
#: 計算を群の数だけ繰り返すので、時間が急に増える(1 回あたり処理群 12 で 8 秒、15 で 26 秒)。
MAX_TREATMENTS = 12

#: 変数としての P は大文字のイタリックで書く。matplotlib の mathtext の書き方。
#: 数値は mathtext の外に置く(中に入れると字送りが変わる)。
P_SYMBOL = r"$\it{P}$"

#: P の有効数字
_P_SIG_DIGITS = 2

#: これより小さい P は "P < 1e-10" と書く(数値誤差で 0 になる領域)
_P_MIN_DISPLAY = 1e-10


class InfiniteValueError(ValueError):
    """検定に渡された値に無限大がある。"""


@dataclass(frozen=True)
class Comparison:
    """試みた比較 1 件の結果。``p`` が None なら検定しておらず、理由が ``skipped`` にある。"""

    name: str
    test: str
    p: float | None = None
    n: tuple[int, int] | None = None
    statistic: float | None = None
    params: dict[str, Any] | None = None
    #: 比べた 2 群の、入力の中での位置(0 始まり)。2 群の比較でないときは None。
    control: int | None = None
    treatment: int | None = None

    @property
    def skipped(self) -> str | None:
        """検定しなかった理由。検定したなら None。"""
        return (self.params or {}).get("skipped")

    def to_record(self) -> dict[str, Any]:
        """:class:`ylabcommon.reporting.StatRecord` と同じ鍵の dict。"""
        record: dict[str, Any] = {"name": self.name, "test": self.test, "p": self.p}
        if self.n is not None:
            record["n"] = list(self.n)
        if self.statistic is not None:
            record["statistic"] = self.statistic
        if self.params:
            record["params"] = dict(self.params)
        return record


def _observed(values: Any, label: str) -> np.ndarray:
    """欠測を除いた値。無限大があれば止める。"""
    v = np.asarray([] if values is None else values, dtype="float64").ravel()
    v = v[~np.isnan(v)]
    n_inf = int(np.isinf(v).sum())
    if n_inf:
        raise InfiniteValueError(
            "group %r has %d infinite value(s) out of %d" % (label, n_inf, v.size))
    return v


def compare_to_control(groups: Sequence[Any], labels: Sequence[str]) -> list[Comparison]:
    """先頭の群を対照として、残りの群と比べる。規則はこのモジュールの冒頭。

    Args:
        groups: 群ごとの個体値(1 個体 1 値)。値の無い群は空の列か None。
        labels: 群の名前。結果の ``name`` は ``<対照>_vs_<処理群>`` になる。

    Returns:
        試みた比較すべて。並びは入力の群の順。

    Raises:
        InfiniteValueError: 値に無限大がある。
    """
    if len(groups) != len(labels):
        raise ValueError("%d groups but %d labels" % (len(groups), len(labels)))
    names = [str(label) for label in labels]
    values = [_observed(g, name) for g, name in zip(groups, names)]
    testable = [i for i, v in enumerate(values) if v.size >= MIN_N]

    if len(testable) < 2:
        return [Comparison("(no comparison)", "none", params={
            "skipped": "only %d group(s) with n >= %d" % (len(testable), MIN_N)})]
    if testable[0] != 0:
        return [Comparison("%s_vs_others" % names[0], "none", params={
            "skipped": "control %r has n = %d, fewer than %d" % (
                names[0], values[0].size, MIN_N)})]

    treatments = testable[1:]
    if len(treatments) > MAX_TREATMENTS:
        return [Comparison("%s_vs_others" % names[0], "steel", params={
            "skipped": "%d treatment groups, more than %d" % (len(treatments), MAX_TREATMENTS)})]

    tested = {i: r for i, r in zip(treatments, _test(values, treatments))}
    test = "mannwhitneyu" if len(treatments) == 1 else "steel"
    conditions: dict[str, Any] = (
        {"alternative": "two-sided"} if test == "mannwhitneyu"
        else {"control": names[0], "adjusted": True})

    out = []
    for i in range(1, len(values)):
        pair: dict[str, Any] = {
            "name": "%s_vs_%s" % (names[0], names[i]),
            "n": (int(values[0].size), int(values[i].size)), "control": 0, "treatment": i}
        if i not in tested:
            out.append(Comparison(test="none", params={
                "skipped": "%r has n = %d, fewer than %d" % (names[i], values[i].size, MIN_N)},
                **pair))
        elif tested[i] is None:
            out.append(Comparison(test=test, params={
                **conditions, "skipped": "all values are identical"}, **pair))
        else:
            statistic, p = tested[i]
            out.append(Comparison(test=test, p=p, statistic=statistic, params=conditions, **pair))
    return out


def _test(values: list[np.ndarray], treatments: list[int]) -> list[Any]:
    """処理群ごとの (統計量, P)。対照と合わせた値がすべて同じ群は None。

    同じ値しか無いと順位の分散が 0 になり、統計量が定義できない。Mann-Whitney は scipy が
    それでも P = 1.0 を返すので、値を見て自分で外す(「差が無いと確かめた」と読まれるため)。
    """
    control = values[0]
    constant = [np.unique(np.concatenate([control, values[i]])).size < 2 for i in treatments]
    if len(treatments) == 1:
        if constant[0]:
            return [None]
        res = mannwhitneyu(control, values[treatments[0]], alternative="two-sided")
        return [(float(res.statistic), float(res.pvalue))]
    with np.errstate(invalid="ignore", divide="ignore"):    # 同じ値だけの群の 0/0
        table = steel_test(control, [values[i] for i in treatments])
    return [None if same else (float(t), float(p))
            for same, t, p in zip(constant, table["t"], table["p_adj"])]


def format_p_value(p: float | None) -> str:
    """図に描く P のラベル。有効数字 2 桁で、P はイタリック(``P = 0.0022``)。

    0.0001 未満は指数で書く(``P = 1.2e-05``)。検定していない(None・NaN)なら空文字で、
    呼び出し側は何も描かない。
    """
    if p is None or not math.isfinite(p):
        return ""
    if p < _P_MIN_DISPLAY:
        return "%s < %g" % (P_SYMBOL, _P_MIN_DISPLAY)
    exponent = math.floor(math.log10(p))
    if exponent < -4:
        return "%s = %.*e" % (P_SYMBOL, _P_SIG_DIGITS - 1, p)
    return "%s = %.*f" % (P_SYMBOL, max(_P_SIG_DIGITS - 1 - exponent, 0), p)
