"""電位固定のテストパルス (seal test) から、ピペット・膜・アクセスの抵抗と膜容量を出す。

取得側 (slice-controller のカメラアプリの patch-clamp mode) がリアルタイムに掛け、
解析側 (slice-analysis) が同じ記録に後から掛け直す。**両方がここを通る** ので、
画面に出た Rs と後で集計した Rs は同じ式から出る。画面 (PyQt6 / pyqtgraph) は
入れない。

何を見ているか
--------------
取得側が DAQ の AO から増幅器へ、**周期的な方形のステップ** (例: 5 mV @ 20 Hz) を
指令電位として出し、一次出力の電流を読む。指令の大きさと周波数は :class:`TestPulseParams`。

ステップに対する電流は、ピペット抵抗 Rs と膜 (Rm ∥ Cm) の直列回路の応答:

    I(t) = ΔV/Rt + (ΔV/Rs - ΔV/Rt) exp(-t/τ),   Rt = Rs + Rm,   τ = Cm Rs Rm / Rt

ここから出すもの (ラボの手順書の定義に合わせる):

* **R_total = ΔV / ΔI_ss** —— ステップの定常電流から。bath では Rp
  (patch-clamp manual "Giga seal" 11.: ``MΩ = 5 mV / nA``)、seal 後は seal 抵抗、
  whole-cell では入力抵抗 (``zero-mg-enlargement-20160812.md`` "Whole cell" 4. の Ri)
* **Rs = ΔV / ΔI_peak** —— ステップ直後の **電流ピーク** から
  (``zero-mg-enlargement-20160812.md`` "Whole cell" 3.: 「initial current peak … for Rs」)
* **Rm = R_total − Rs**
* **Cm** —— 過渡電流の電荷 Q から。``Cm = Q Rt² / (ΔV Rm²)``
  (上の式を積分: ``Q = ∫(I − I_ss)dt = ΔV Cm Rm²/Rt²``)。
  **ピークではなく電荷で出す** のは、増幅器の低域通過 (一次出力は filtered) で
  ピークは削れても面積は保たれるから
* **τ** —— 過渡の減衰を片対数で直線あてはめ。``rs_extrapolated_mohm`` は
  その直線を立ち上がりの時刻へ外挿したピークで出した Rs (filter で削れたぶんを戻す)。
  手順書の定義 (生のピーク) と並べて記録に残し、**どちらを採るかは実験者が決める**
* **holding_pa** —— ステップの無い半周期の平均電流

**Rs・Rm・Cm・τ は過渡があるときだけ出す。** bath (純抵抗) と seal (GΩ、過渡は
Cp 補償で消える) ではピークが定常と同じで、そこから出る Rs は雑音の最大値を
割った数字にしかならない。``transient_detected`` が偽なら ``None`` で残す。

パルスの位置
------------
**指令から決める。波形からは探さない** (SY 2026-12-30)。AO は AI と同じ標本クロックで動くので、
パルス k の立ち上がりは ``first_onset + k × 周期`` (標本番号) と決まる。波形を見て探すと、
雑音をパルスと取り違え、小さいステップを見落とす。

:func:`command_period_mv` が出す 1 周期ぶんと、:class:`PulseSweeps` が切り出す位置は同じ
:func:`sweep_shape` から作るので、食い違わない。

単位は名前に付ける: ``*_pa`` [pA]、``*_mohm`` [MΩ]、``*_pf`` [pF]、``*_ms`` [ms]、
``*_fc`` [fC]。``ΔV`` は mV、電流は pA なので ``R [MΩ] = ΔV [mV] / ΔI [pA] × 1000``。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

#: mV / pA -> MΩ。
MV_PER_PA_TO_MOHM = 1000.0


@dataclass(frozen=True)
class TestPulseParams:
    """出す指令と、測り方のパラメータ。

    (名前が ``Test`` で始まるが pytest のテストではない: ``__test__ = False``。)

    ``delta_v_mv`` と ``frequency_hz`` は **AO から出す指令**。他は測り方の約束で、既定は
    実装者が決めたもの (ラボの文書に由来する値ではない)。結果と一緒に記録する。
    """

    __test__ = False

    #: ステップの大きさ [mV]。符号つき (+ なら指令が上がる半周期がパルス)。
    delta_v_mv: float
    #: 周波数 [Hz]。周期は整数標本に丸める (:func:`pulse_period`)。
    frequency_hz: float
    #: 1 周期のうちパルスが占める割合。
    duty: float = 0.5
    #: 立ち上がりの前後で平均に入れない時間 [ms]。
    guard_ms: float = 0.3
    #: 半周期の末尾のどれだけを「定常」「ベースライン」の平均に使うか。
    window_fraction: float = 0.3
    #: 立ち上がりからピークを探す幅 [ms]。
    peak_window_ms: float = 3.0
    #: 「過渡がある」とみなす、ピークと定常の差の下限 (定常区間の頑健 SD の倍数)。
    #: 過渡が無ければ Rs・Rm・Cm・τ は出さない (bath と seal では定義できない)。
    transient_sigma: float = 5.0
    #: τ のあてはめに使う点の下限 (雑音の頑健 SD の倍数) と最小点数。
    fit_floor_sigma: float = 3.0
    fit_min_points: int = 4

    def as_record(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class PhaseThresholds:
    """位相 (bath / sealed / whole-cell) を名付ける閾値。

    根拠があるのは 2 つだけ:

    * ``seal_min_mohm`` 1000 —— 「1 GΩ corresponds to about −65 pA; in practice
      −70 pA is accepted as sealed」(patch-clamp manual "Giga seal" 17.)
    * ``rs_max_mohm`` 35 —— 「Rs below 35 MΩ」(同 "Whole cell"。20–30 と 20–35 の
      2 通りが書かれているのは Known gaps のとおりで、広いほうを採った)

    残りは **実装者の既定で、ラボの文書に由来しない**。bath と whole-cell の境は
    過渡の有無 (膜容量) で分けるしかなく、その値はまだ誰も決めていない。
    """

    seal_min_mohm: float = 1000.0
    rs_max_mohm: float = 35.0
    #: これ未満の R_total は bath (ピペットが液に入っているだけ)。実装者の既定。
    bath_max_mohm: float = 50.0
    #: whole-cell とみなす膜容量の下限 [pF]。実装者の既定。
    whole_cell_min_cm_pf: float = 10.0

    def as_record(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


PHASE_NONE = "none"          # パルスが無い / 測れない
PHASE_BATH = "bath"
PHASE_APPROACH = "approach"  # bath より高いが seal ではなく、過渡も無い
PHASE_SEALED = "sealed"
PHASE_WHOLE_CELL = "whole_cell"
PHASES = (PHASE_NONE, PHASE_BATH, PHASE_APPROACH, PHASE_SEALED, PHASE_WHOLE_CELL)


@dataclass(frozen=True)
class PulseMetrics:
    """パルス 1 つの測定。添字は **渡した配列の中** の位置 (呼ぶ側が絶対位置へ直す)。"""

    onset_idx: int
    offset_idx: int
    holding_pa: float
    delta_i_ss_pa: float
    delta_i_peak_pa: float
    #: 電流の変化が 0 以下 (雑音に埋もれた、または指令と逆向き) なら ``None``。
    r_total_mohm: float | None
    charge_fc: float
    #: ピークが定常より ``transient_sigma`` × 雑音だけ大きいか。これが偽なら
    #: 下の 6 つは ``None`` —— 過渡の無い応答 (bath / seal) に Rs や Cm は無い。
    transient_detected: bool = False
    rs_mohm: float | None = None
    rm_mohm: float | None = None
    cm_pf: float | None = None
    #: 減衰のあてはめから。あてはめられなければ ``None`` (0 で埋めない)。
    tau_ms: float | None = None
    rs_extrapolated_mohm: float | None = None
    cm_from_tau_pf: float | None = None

    def as_record(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ helpers

def _robust_sd(x: np.ndarray) -> float:
    """1.4826 × MAD。外れ値 (ステップそのもの) に引きずられない雑音の目安。"""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def _samples(ms: float, fs_hz: float) -> int:
    return int(round(ms * 1e-3 * fs_hz))


def baseline_window(onset: int, offset: int, fs_hz: float,
                    params: TestPulseParams) -> tuple[int, int]:
    """パルスの直前の **ベースライン** の区間 ``[lo, hi)``。holding を測るところ。"""
    win = max(int(round((offset - onset) * params.window_fraction)), 2)
    return onset - win, onset - max(_samples(params.guard_ms, fs_hz), 1)


def irms_pa(y: np.ndarray) -> float | None:
    """渡した標本の、平均からのずれの二乗平均平方根。2 点に満たなければ ``None``。

    帯域は渡したまま。Commander に合わせた雑音は :func:`baseline_irms_pa`。
    """
    return float(np.std(y)) if y.shape[0] >= 2 else None


#: 1 周期ぶんの波形を切り出すとき、立ち上がりの前に入れる時間 (周期に対する割合)。
#: ベースラインの区間 (半周期の ``window_fraction``) が入る長さ。
SWEEP_PRE_FRACTION = 0.25


def pulse_period(fs_hz: float, params: TestPulseParams) -> int:
    """1 周期の標本数。指令も切り出しもこの整数を使う。"""
    if not params.frequency_hz > 0:
        raise ValueError("frequency_hz must be positive; got %r" % (params.frequency_hz,))
    period = int(round(fs_hz / params.frequency_hz))
    if period < 4:
        raise ValueError("frequency_hz=%g at %g Hz leaves %d samples per period; "
                         "the pulse cannot be resolved." % (params.frequency_hz, fs_hz, period))
    return period


def pulse_length(fs_hz: float, params: TestPulseParams) -> int:
    """パルス 1 つの標本数。"""
    return int(round(pulse_period(fs_hz, params) * params.duty))


def sweep_shape(fs_hz: float, params: TestPulseParams) -> tuple[int, int]:
    """1 周期ぶんの波形の、立ち上がりの ``(前, 後)`` の標本数。"""
    period = pulse_period(fs_hz, params)
    pre = int(round(period * SWEEP_PRE_FRACTION))
    return pre, period - pre


# ------------------------------------------------------------------ noise

#: 雑音の Irms の帯域の上端 [Hz] と次数。MultiClamp 700B Commander の Irms メータに合わせる:
#: 「The measurement is made with a bandwidth of 30 Hz to 5 kHz (4-pole Butterworth filter)」
#: (MultiClamp 700B Theory and Operation, "Noise")。下端も 4 次としたのは実装者の読み。
IRMS_HIGHPASS_HZ = 30.0
IRMS_LOWPASS_HZ = 5000.0
IRMS_LOWPASS_ORDER = 4
#: 商用電源の周波数 [Hz]。ハムを偏りなく数える区間の長さを決めるためだけに使う。
MAINS_HZ = 50.0
#: 切り出した波形の頭で、低域通過が落ち着くまで待つ時間 [ms] (極の時定数は最長 0.08 ms)。
_IRMS_SETTLE_MS = 1.0


def noise_window(fs_hz: float, params: TestPulseParams) -> tuple[int, int]:
    """雑音を測る区間 ``[lo, hi)``。:func:`sweep_shape` で切り出した波形の中の位置。

    パルスの直前で終わる。長さは電源の 1 周期、入らなければ半周期: どちらもハムの二乗平均が
    位相によらない。どちらも入らない速いパルスでは holding と同じ :func:`baseline_window` で、
    ハムの数え方は位相で変わる。
    """
    _require_irms_sampling(fs_hz)
    pre, _ = sweep_shape(fs_hz, params)
    lo, hi = baseline_window(pre, pre + pulse_length(fs_hz, params), fs_hz, params)
    settle = _samples(_IRMS_SETTLE_MS, fs_hz)
    for cycles in (1.0, 0.5):
        n = int(round(cycles * fs_hz / MAINS_HZ))
        if hi - n >= settle:
            return hi - n, hi
    return lo, hi


def _require_irms_sampling(fs_hz: float) -> None:
    if not fs_hz > 2 * IRMS_LOWPASS_HZ:
        raise ValueError("Irms needs sampling above %g Hz; got %g Hz."
                         % (2 * IRMS_LOWPASS_HZ, fs_hz))


class IrmsMeter:
    """**パルスを出していない** 連続した電流の Irms [pA] (30 Hz〜5 kHz)。Commander のメータと同じ帯域。

    チャンクを順に渡すと、そのチャンクの値を返す。フィルタはチャンクをまたいで続く。
    最初の :data:`SETTLE_S` は、フィルタの立ち上がりと直前のパルスの過渡が入るので使わない
    (それが終わるまで ``None``)。
    """

    #: 高域通過の最も遅い極の時定数 (約 14 ms) の 14 倍。
    SETTLE_S = 0.2

    def __init__(self, fs_hz: float) -> None:
        from scipy.signal import butter
        _require_irms_sampling(fs_hz)
        self.__sos = np.concatenate([
            butter(IRMS_LOWPASS_ORDER, IRMS_HIGHPASS_HZ, "highpass", fs=fs_hz, output="sos"),
            butter(IRMS_LOWPASS_ORDER, IRMS_LOWPASS_HZ, "lowpass", fs=fs_hz, output="sos")])
        self.__state: np.ndarray | None = None
        self.__skip = int(round(self.SETTLE_S * fs_hz))

    def feed(self, chunk: np.ndarray) -> float | None:
        from scipy.signal import sosfilt, sosfilt_zi
        y = np.asarray(chunk, dtype=np.float64).ravel()
        if y.shape[0] == 0:
            return None
        if self.__state is None:
            # holding の段差を作らない
            self.__state = sosfilt_zi(self.__sos) * y[0]
        y, self.__state = sosfilt(self.__sos, y, zi=self.__state)
        skip, self.__skip = self.__skip, max(self.__skip - y.shape[0], 0)
        y = y[skip:]
        return float(np.sqrt(np.mean(y ** 2))) if y.shape[0] else None


def baseline_irms_pa(waves: Sequence[np.ndarray] | np.ndarray, fs_hz: float,
                     params: TestPulseParams) -> float | None:
    """続いたパルスの波形 (:class:`PulseSweep` の ``wave_pa``) から、ベースラインの雑音 Irms [pA]。

    Commander の Irms (30 Hz〜5 kHz) の **近似**。同じ帯域で測るのはパルスを止めたときの
    :class:`IrmsMeter`。**パルスは入らない**: 使うのは立ち上がりより
    前だけで、フィルタも因果的 (後ろの標本を見ない) なので、ステップも染み込まない。前のパルスの
    過渡は、減衰が遅ければ裾が残る。

    * 上端: :data:`IRMS_LOWPASS_HZ` の低域通過。A/D の折り返しは戻せない
    * 下端: 隣り合う 2 パルスごとに共通の平均を引き、二乗平均を全部の組で平均する。遅いドリフトは
      組の中の変化しか入らず、パルスの数を増やしても増えない。区間が飛び飛びなので 30 Hz の
      高域通過そのものではなく、10〜30 Hz の揺れは残る
    * ハム: 20 Hz のパルスでは隣の区間が 50 Hz の逆位相 (2.5 周期後) なので、共通の平均が 0 に
      なり、減らずに入る。区間ごとに平均を引くと減る。**1 パルスだけ** なら引くしかなく、区間が
      1 周期に満たなければハムは小さく出る
    """
    if len(waves) == 0:
        return None
    from scipy.signal import butter, sosfilt, sosfilt_zi
    lo, hi = noise_window(fs_hz, params)
    y = np.stack([np.asarray(w, dtype=np.float64)[:hi] for w in waves])
    sos = butter(IRMS_LOWPASS_ORDER, IRMS_LOWPASS_HZ, fs=fs_hz, output="sos")
    first = y[:, 0]
    # 最初の標本がずっと続いていたとみなして始める (holding の段差を作らない)
    y, _ = sosfilt(sos, y, axis=1, zi=sosfilt_zi(sos)[:, None, :] * first[None, :, None])
    y = y[:, lo:hi]
    pairs = np.concatenate([y[:-1], y[1:]], axis=1) if y.shape[0] > 1 else y
    return float(np.sqrt(np.mean(np.var(pairs, axis=1))))


def command_period_mv(fs_hz: float, params: TestPulseParams) -> np.ndarray:
    """AO から繰り返し出す指令の 1 周期ぶん [mV]。

    立ち上がりは :func:`sweep_shape` の「前」の位置。最初のパルスにもベースラインがある。
    """
    if params.delta_v_mv == 0:
        raise ValueError("delta_v_mv is 0; no resistance can be derived from a 0 mV step.")
    pre, post = sweep_shape(fs_hz, params)
    length = pulse_length(fs_hz, params)
    lo, hi = baseline_window(pre, pre + length, fs_hz, params)
    if hi - lo < 2:
        raise ValueError("frequency_hz=%g at %g Hz sampling leaves no baseline to measure; "
                         "lower it." % (params.frequency_hz, fs_hz))
    wave = np.zeros(pre + post, dtype=np.float64)
    wave[pre:pre + length] = params.delta_v_mv
    return wave


# ------------------------------------------------------------------ per pulse

def analyse_pulse(y: np.ndarray, fs_hz: float, onset: int, offset: int,
                  params: TestPulseParams) -> PulseMetrics | None:
    """パルス 1 つ (``y[onset:offset]``) を測る。

    ベースラインは **直前の半周期の末尾**、定常は **このパルスの末尾** の平均
    (``window_fraction``、立ち上がりの前後 ``guard_ms`` を除く)。区間が配列の外なら
    ``None``。電流の変化が 0 以下のパルスも **返す** (``r_total_mohm`` だけ ``None``):
    捨てると、GΩ の seal では大きく出たパルスだけが残り、抵抗が小さく偏る。
    """
    y = np.asarray(y, dtype=np.float64)
    length = int(offset - onset)
    guard = max(_samples(params.guard_ms, fs_hz), 1)
    win = max(int(round(length * params.window_fraction)), 2)
    base_lo, base_hi = baseline_window(onset, offset, fs_hz, params)
    ss_lo, ss_hi = offset - win, offset - guard
    if base_lo < 0 or base_hi <= base_lo or ss_hi <= ss_lo or offset > y.shape[0]:
        return None
    sign = 1.0 if params.delta_v_mv > 0 else -1.0
    dv = abs(params.delta_v_mv)

    i_base = float(np.mean(y[base_lo:base_hi]))
    i_ss = float(np.mean(y[ss_lo:ss_hi]))
    delta_ss = sign * (i_ss - i_base)
    peak_n = max(_samples(params.peak_window_ms, fs_hz), 1)
    seg = sign * (y[onset:min(onset + peak_n, offset)] - i_base)
    if seg.size == 0:
        return None
    p = int(np.argmax(seg))
    delta_peak = float(seg[p])
    delta_peak = max(delta_peak, delta_ss)   # ピークは定常より小さくならない

    r_total = _r_total_mohm(delta_ss, dv)

    # 電荷: パルス区間の (I − I_ss) を積分 (sign を掛けて正に)。
    dt = 1.0 / fs_hz
    q_pa_s = float(np.sum(sign * (y[onset:offset] - i_ss)) * dt)
    charge_fc = q_pa_s * 1e3                 # pA·s = 1e-12 C = 1e3 fC

    # 過渡があるか: ピークが定常より雑音の transient_sigma 倍以上大きいか。
    noise = _robust_sd(y[ss_lo:ss_hi])
    transient = (delta_peak - delta_ss) > params.transient_sigma * noise
    if not transient or r_total is None:
        return PulseMetrics(
            onset_idx=int(onset), offset_idx=int(offset), holding_pa=i_base,
            delta_i_ss_pa=delta_ss, delta_i_peak_pa=delta_peak, r_total_mohm=r_total,
            charge_fc=charge_fc, transient_detected=False)

    rs = dv / delta_peak * MV_PER_PA_TO_MOHM
    rm = r_total - rs
    cm_pf = _cm_from_charge(charge_fc, dv, r_total, rm)
    tau_ms, rs_ext, cm_tau = _fit_decay(y, fs_hz, onset, offset, onset + p, i_ss,
                                        delta_ss, sign, dv, r_total, rm, params)
    return PulseMetrics(
        onset_idx=int(onset), offset_idx=int(offset), holding_pa=i_base,
        delta_i_ss_pa=delta_ss, delta_i_peak_pa=delta_peak, r_total_mohm=r_total,
        charge_fc=charge_fc, transient_detected=True, rs_mohm=rs, rm_mohm=rm,
        cm_pf=cm_pf, tau_ms=tau_ms, rs_extrapolated_mohm=rs_ext, cm_from_tau_pf=cm_tau)


def _r_total_mohm(delta_ss_pa: float, dv_mv: float) -> float | None:
    return dv_mv / delta_ss_pa * MV_PER_PA_TO_MOHM if delta_ss_pa > 0 else None


def _cm_from_charge(charge_fc: float, dv_mv: float, r_total_mohm: float,
                    rm_mohm: float) -> float | None:
    """``Cm = Q Rt² / (ΔV Rm²)``。fC / mV = pF なので単位はそのまま pF。

    Rm が 0 以下 (ピークが定常と同じ) か電荷が負なら定義できないので ``None``。
    """
    if rm_mohm <= 0 or dv_mv <= 0 or charge_fc <= 0:
        return None
    return charge_fc / dv_mv * (r_total_mohm / rm_mohm) ** 2


def _fit_decay(y: np.ndarray, fs_hz: float, onset: int, offset: int, peak_idx: int,
               i_ss: float, delta_ss: float, sign: float, dv: float,
               r_total: float, rm: float, params: TestPulseParams
               ) -> tuple[float | None, float | None, float | None]:
    """ピークの次の標本から、(I − I_ss) が雑音の床へ落ちるまでを片対数であてはめる。"""
    dt = 1.0 / fs_hz
    tail = sign * (y[peak_idx + 1:offset] - i_ss)
    if tail.size < params.fit_min_points:
        return None, None, None
    # 雑音の床: 定常区間の頑健 SD。
    win = max(int(round((offset - onset) * params.window_fraction)), 2)
    floor = params.fit_floor_sigma * _robust_sd(y[offset - win:offset])
    above = tail > max(floor, 0.0)
    # 最初に床を割ったところまで (そのあと雑音で戻っても使わない)。
    stop = int(np.argmin(above)) if not above.all() else tail.size
    if stop < params.fit_min_points:
        return None, None, None
    t = (np.arange(stop, dtype=np.float64) + (peak_idx + 1 - onset)) * dt
    ln = np.log(tail[:stop])
    slope, intercept = np.polyfit(t, ln, 1)
    if not slope < 0:
        return None, None, None
    tau_s = -1.0 / slope
    amp0 = float(np.exp(intercept))            # t = onset での過渡の振幅
    delta_peak_ext = delta_ss + amp0
    rs_ext = dv / delta_peak_ext * MV_PER_PA_TO_MOHM if delta_peak_ext > 0 else None
    rs_fit = rs_ext if rs_ext else None
    cm_tau = None
    if rs_fit and rm > 0:
        # τ = Cm Rs Rm / Rt  ->  Cm = τ Rt / (Rs Rm)。s·MΩ/MΩ² = s/MΩ = µF; ×1e6 で pF。
        rm_fit = r_total - rs_fit
        if rm_fit > 0:
            cm_tau = tau_s * r_total / (rs_fit * rm_fit) * 1e6
    return tau_s * 1e3, rs_fit, cm_tau


# ------------------------------------------------------------------ sweeps

@dataclass(frozen=True)
class PulseSweep:
    """パルス 1 つを含む 1 周期ぶん。立ち上がりは :func:`sweep_shape` の「前」の位置。"""

    onset_idx: int          # 記録の先頭からの標本番号
    wave_pa: np.ndarray


class PulseSweeps:
    """チャンクを順に渡して、1 周期が揃ったパルスを受け取る。

    ``first_onset`` は、最初のパルスの立ち上がりが **電流に** 現れる標本番号 (取得側が、AO の
    指令の位置と AO → AI の遅れから決める)。以後は周期ごとに、隙間も重なりもなく並ぶ。
    """

    def __init__(self, fs_hz: float, params: TestPulseParams, first_onset: int) -> None:
        self.__pre, self.__post = sweep_shape(fs_hz, params)
        if first_onset < self.__pre:
            raise ValueError("first_onset=%d leaves no baseline before the first pulse; "
                             "it must be %d or more." % (first_onset, self.__pre))
        self.__next_onset = int(first_onset)
        self.__buffer = np.zeros(0, dtype=np.float64)
        self.__start = 0                             # buffer[0] の標本番号

    def feed(self, chunk: np.ndarray) -> list[PulseSweep]:
        y = np.concatenate([self.__buffer, np.asarray(chunk, dtype=np.float64).ravel()])
        end = self.__start + y.shape[0]
        out: list[PulseSweep] = []
        while self.__next_onset + self.__post <= end:
            lo = self.__next_onset - self.__pre - self.__start
            out.append(PulseSweep(self.__next_onset,
                                  y[lo:lo + self.__pre + self.__post].copy()))
            self.__next_onset += self.__pre + self.__post
        keep = max(self.__next_onset - self.__pre - self.__start, 0)
        self.__buffer = y[keep:]
        self.__start += min(keep, y.shape[0])
        return out


def analyse_sweep(sweep: PulseSweep, fs_hz: float, params: TestPulseParams) -> PulseMetrics:
    """1 周期ぶんを測る。添字は記録の先頭からの標本番号。"""
    pre, _ = sweep_shape(fs_hz, params)
    length = pulse_length(fs_hz, params)
    m = analyse_pulse(sweep.wave_pa, fs_hz, pre, pre + length, params)
    if m is None:
        raise ValueError("%g Hz at %g Hz sampling leaves no baseline or steady window; "
                         "lower frequency_hz." % (params.frequency_hz, fs_hz))
    return replace(m, onset_idx=sweep.onset_idx, offset_idx=sweep.onset_idx + length)


# ------------------------------------------------------------------ average

@dataclass(frozen=True)
class PulseAverage:
    """続いた ``n_pulses`` 個のパルスを、立ち上がりで揃えて加算平均した 1 周期ぶん。

    添字は記録の先頭からの絶対位置。``wave_pa`` の立ち上がりは :func:`sweep_shape` の
    「前」の位置にある。
    """

    wave_pa: np.ndarray
    n_pulses: int
    #: 平均に入った区間 ``[start_sample, end_sample)`` (最初の 1 周期の頭から最後の終わりまで)。
    start_sample: int
    end_sample: int
    first_onset_idx: int
    last_onset_idx: int
    #: 平均する前の各パルスから測った雑音 (:func:`baseline_irms_pa`)。**平均波形からは戻せない。**
    noise_irms_pa: float | None


class PulseAverager:
    """:class:`PulseSweeps` が返したものを順に渡し、``n_pulses`` 個ごとの平均を受け取る。

    平均は重ならず、間も空かない。**電流が見えているかに関わらず全部のパルスが入る** ので、
    GΩ の seal でもステップの大きさは偏らない。
    """

    def __init__(self, fs_hz: float, params: TestPulseParams, n_pulses: int) -> None:
        if int(n_pulses) < 1:
            raise ValueError("n_pulses must be 1 or more; got %r" % (n_pulses,))
        self.n_pulses = int(n_pulses)
        self.__fs_hz, self.__params = fs_hz, params
        noise_window(fs_hz, params)          # 雑音を測れない標本化は、記録を始める前に断る
        self.__pre, self.__post = sweep_shape(fs_hz, params)
        self.__block: list[PulseSweep] = []

    def feed(self, sweeps: Sequence[PulseSweep]) -> list[PulseAverage]:
        out: list[PulseAverage] = []
        for sweep in sweeps:
            self.__block.append(sweep)
            if len(self.__block) == self.n_pulses:
                out.append(self.__close())
        return out

    def finish(self) -> list[PulseAverage]:
        """記録の終わり。数の足りない最後の平均を、入っているぶんで閉じる。"""
        return [self.__close()] if self.__block else []

    def __close(self) -> PulseAverage:
        block, self.__block = self.__block, []
        waves = np.stack([s.wave_pa for s in block])
        first, last = block[0].onset_idx, block[-1].onset_idx
        return PulseAverage(
            wave_pa=waves.mean(axis=0), n_pulses=len(block),
            start_sample=first - self.__pre, end_sample=last + self.__post,
            first_onset_idx=first, last_onset_idx=last,
            noise_irms_pa=baseline_irms_pa(waves, self.__fs_hz, self.__params))


def analyse_average(average: PulseAverage, fs_hz: float,
                    params: TestPulseParams) -> PulseMetrics:
    """平均波形 1 本を、パルス 1 つと同じ式で測る。添字は最初のパルスの絶対位置。

    雑音が減っているので ``transient_detected`` は 1 つずつ測ったときより出やすい。
    """
    period = pulse_period(fs_hz, params)
    if average.wave_pa.shape[0] != period:
        raise ValueError("The average holds %d samples but one period at %g Hz is %d; "
                         "frequency_hz must be the one it was averaged with."
                         % (average.wave_pa.shape[0], params.frequency_hz, period))
    return analyse_sweep(PulseSweep(average.first_onset_idx, average.wave_pa), fs_hz, params)


# ------------------------------------------------------------------ summary / phase

SUMMARY_KEYS = ("holding_pa", "delta_i_ss_pa", "delta_i_peak_pa", "r_total_mohm",
                "rs_mohm", "rm_mohm", "cm_pf", "tau_ms", "rs_extrapolated_mohm",
                "cm_from_tau_pf", "charge_fc")


def summarize(metrics: list[PulseMetrics], params: TestPulseParams) -> dict[str, Any]:
    """パルス群の中央値。無いものは ``None`` (0 で埋めない)。

    ``r_total_mohm`` は抵抗の中央値ではなく **電流の変化の中央値から** 出す。抵抗の無い
    パルス (変化が 0 以下) を除いて中央値を取ると、小さいほうへ偏るため。
    """
    out: dict[str, Any] = {"n_pulses": len(metrics)}
    for key in SUMMARY_KEYS:
        values = [getattr(m, key) for m in metrics if getattr(m, key) is not None]
        out[key] = float(np.median(values)) if values else None
    if out["delta_i_ss_pa"] is not None:
        out["r_total_mohm"] = _r_total_mohm(out["delta_i_ss_pa"], abs(params.delta_v_mv))
    return out


def classify_phase(summary: dict[str, Any],
                   thresholds: PhaseThresholds | None = None) -> str:
    """要約から位相の名前を付ける。閾値は :class:`PhaseThresholds` (根拠はそこに)。"""
    th = thresholds or PhaseThresholds()
    rt = summary.get("r_total_mohm")
    cm = summary.get("cm_pf")
    if rt is None or not summary.get("n_pulses"):
        return PHASE_NONE
    if rt >= th.seal_min_mohm:
        return PHASE_SEALED
    if cm is not None and cm >= th.whole_cell_min_cm_pf and rt > th.bath_max_mohm:
        return PHASE_WHOLE_CELL
    if rt < th.bath_max_mohm:
        return PHASE_BATH
    return PHASE_APPROACH


def simulate_response(fs_hz: float, duration_s: float, params: TestPulseParams,
                      rs_mohm: float, rm_mohm: float, cm_pf: float,
                      holding_pa: float = 0.0, noise_pa: float = 0.0,
                      first_onset: int = 0, filter_tau_ms: float = 0.0,
                      rng: np.random.Generator | None = None) -> np.ndarray:
    """Rs–(Rm ∥ Cm) 回路の seal test 応答を合成する (テストとエミュレータ用)。

    ``filter_tau_ms`` > 0 なら一次の低域通過を通す (増幅器の出力フィルタの代わり)。
    ``cm_pf`` が 0 なら純抵抗 (bath / seal)。最初の立ち上がりは ``first_onset`` 標本目
    (負でもよい。周期で折り返す)。
    """
    n = int(round(duration_s * fs_hz))
    dt = 1.0 / fs_hz
    in_pulse = ((np.arange(n) - int(first_onset)) % pulse_period(fs_hz, params)
                < pulse_length(fs_hz, params))
    dv = params.delta_v_mv                     # mV, signed
    rt = rs_mohm + rm_mohm
    i_ss = dv / rt * MV_PER_PA_TO_MOHM          # pA
    y = holding_pa + np.where(in_pulse, i_ss, 0.0)
    if cm_pf > 0 and rm_mohm > 0:
        tau_s = cm_pf * 1e-12 * (rs_mohm * 1e6) * (rm_mohm * 1e6) / (rt * 1e6)
        amp = (dv / rs_mohm - dv / rt) * MV_PER_PA_TO_MOHM
        edges = np.flatnonzero(np.diff(in_pulse.astype(np.int8)))
        kernel_n = int(min(max(round(10 * tau_s * fs_hz), 2), n))
        kernel = amp * np.exp(-np.arange(kernel_n) * dt / tau_s)
        for e in edges:
            s = 1.0 if in_pulse[e + 1] else -1.0
            stop = min(e + 1 + kernel_n, n)
            y[e + 1:stop] += s * kernel[: stop - e - 1]
    if filter_tau_ms > 0:
        from scipy.signal import lfilter
        a = dt / (filter_tau_ms * 1e-3 + dt)
        # 一次 IIR: out[j] = out[j-1] + a (y[j] - out[j-1])。初期値は y[0]。
        y = lfilter([a], [1.0, -(1.0 - a)], y, zi=[(1.0 - a) * y[0]])[0]
    if noise_pa > 0:
        rng = rng or np.random.default_rng(0)
        y = y + rng.normal(0.0, noise_pa, n)
    return y
