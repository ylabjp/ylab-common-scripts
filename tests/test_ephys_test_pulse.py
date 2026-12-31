"""seal test (テストパルス) の指令・切り出しと Rs / Rm / Cm の測定。

期待値は :func:`simulate_response` の回路の **真値** で、測り方の精度 (フィルタで
削れたピーク、定常に届かない 50 Hz) が許す幅を見ている。
"""
from __future__ import annotations

import numpy as np
import pytest

from ylabcommon.ephys.test_pulse import (
    PHASE_APPROACH,
    PHASE_BATH,
    PHASE_NONE,
    PHASE_SEALED,
    PHASE_WHOLE_CELL,
    PhaseThresholds,
    PulseAverager,
    PulseSweeps,
    IrmsMeter,
    TestPulseParams,
    analyse_average,
    analyse_pulse,
    analyse_sweep,
    baseline_irms_pa,
    classify_phase,
    command_period_mv,
    noise_window,
    simulate_response,
    summarize,
    sweep_shape,
)

FS = 20000.0
P20 = TestPulseParams(delta_v_mv=5.0, frequency_hz=20.0)
IN_BAND = np.sqrt(0.5)    # 0〜10 kHz の白色雑音のうち、5 kHz までに入る割合 (rms)
ONSET = 251      # 指令は 250 標本目で上がり、電流には 1 標本遅れて出る


def _whole_cell(duration_s=1.0, noise=3.0, params=P20, first_onset=ONSET, **kw):
    kw.setdefault("rs_mohm", 20.0)
    kw.setdefault("rm_mohm", 200.0)
    kw.setdefault("cm_pf", 100.0)
    kw.setdefault("holding_pa", -50.0)
    return simulate_response(FS, duration_s, params, noise_pa=noise, filter_tau_ms=0.05,
                             first_onset=first_onset, **kw)


def _sweeps(y, params=P20, first_onset=ONSET, chunk=5000):
    cutter = PulseSweeps(FS, params, first_onset)
    return [s for i in range(0, y.shape[0], chunk) for s in cutter.feed(y[i:i + chunk])]


def _measure(y, params=P20, first_onset=ONSET):
    return [analyse_sweep(s, FS, params) for s in _sweeps(y, params, first_onset)]


# --- 指令と切り出し --------------------------------------------------------------

def test_the_command_is_one_period_with_the_step_where_the_sweep_expects_it():
    wave = command_period_mv(FS, P20)
    assert wave.shape == (1000,)
    assert np.flatnonzero(wave).tolist() == list(range(250, 750))
    assert set(wave[250:750]) == {5.0}
    assert sweep_shape(FS, P20) == (250, 750)
    # 割り切れない周波数でも、繰り返せる整数標本の 1 周期になる
    odd = TestPulseParams(delta_v_mv=-5.0, frequency_hz=30.0)
    assert command_period_mv(FS, odd).shape == (667,) and command_period_mv(FS, odd).min() == -5.0


def test_a_zero_step_or_an_impossible_frequency_is_refused():
    with pytest.raises(ValueError, match="delta_v_mv"):
        command_period_mv(FS, TestPulseParams(delta_v_mv=0.0, frequency_hz=20.0))
    for hz in (0.0, -20.0, 500.0, 10000.0):
        with pytest.raises(ValueError, match="frequency_hz"):
            command_period_mv(FS, TestPulseParams(delta_v_mv=5.0, frequency_hz=hz))
    with pytest.raises(ValueError, match="first_onset"):
        PulseSweeps(FS, P20, 249)


@pytest.mark.parametrize("chunk", [170, 1000, 5000, 5001, 40000])
def test_sweeps_tile_the_trace_whatever_the_chunk_size(chunk):
    y = _whole_cell(duration_s=2.0)
    sweeps = _sweeps(y, chunk=chunk)
    assert [s.onset_idx for s in sweeps] == [ONSET + 1000 * k for k in range(39)]
    np.testing.assert_array_equal(np.concatenate([s.wave_pa for s in sweeps]), y[1:39001])


def test_positions_do_not_depend_on_what_the_current_looks_like():
    """雑音だけでも、位置は指令のとおり。波形から探していない。"""
    y = np.random.default_rng(1).normal(0.0, 3.0, 20000)
    assert [s.onset_idx for s in _sweeps(y)] == [ONSET + 1000 * k for k in range(19)]


# --- 測定 ----------------------------------------------------------------------

def test_whole_cell_values_match_the_circuit():
    y = _whole_cell()
    metrics = _measure(y)
    s = summarize(metrics, P20)
    assert s["n_pulses"] == 19
    assert s["holding_pa"] == pytest.approx(-50.0, abs=1.0)
    assert s["r_total_mohm"] == pytest.approx(220.0, rel=0.03)
    # 生のピークはフィルタで削れるので Rs は少し大きく出る (手順書の定義のまま)。
    assert 19.0 < s["rs_mohm"] < 24.0
    # 外挿したピークは真値に戻る。
    assert s["rs_extrapolated_mohm"] == pytest.approx(20.0, rel=0.06)
    assert s["rm_mohm"] == pytest.approx(200.0, rel=0.05)
    assert s["cm_pf"] == pytest.approx(100.0, rel=0.05)
    assert s["cm_from_tau_pf"] == pytest.approx(100.0, rel=0.08)
    # τ = Cm Rs Rm / Rt = 100 pF x 18.18 MΩ = 1.82 ms
    assert s["tau_ms"] == pytest.approx(1.82, rel=0.1)
    assert classify_phase(s) == PHASE_WHOLE_CELL


def test_negative_step_and_50_hz_are_handled():
    p = TestPulseParams(delta_v_mv=-5.0, frequency_hz=50.0)
    y = simulate_response(FS, 1.0, p, noise_pa=3.0, filter_tau_ms=0.05, first_onset=101,
                          rs_mohm=30.0, rm_mohm=400.0, cm_pf=60.0, holding_pa=-50.0)
    metrics = _measure(y, p, 101)
    assert len(metrics) == 49
    s = summarize(metrics, p)
    assert s["holding_pa"] == pytest.approx(-50.0, abs=2.0)
    assert s["cm_pf"] == pytest.approx(60.0, rel=0.08)
    assert s["rs_extrapolated_mohm"] == pytest.approx(30.0, rel=0.08)
    # 10 ms のパルスでは定常に届ききらないので R_total は小さめに出る
    # (手順書が「Rs が大きいときは 20 Hz」と言う理由)。真値 430 MΩ。
    assert 330.0 < s["r_total_mohm"] <= 430.0


def test_bath_and_seal_report_no_rs_or_cm():
    """過渡の無い応答に Rs と Cm は無い。雑音の最大値から作った数字を出さない。"""
    bath = simulate_response(FS, 1.0, P20, rs_mohm=6.5, rm_mohm=0.0, cm_pf=0.0,
                             noise_pa=3.0, first_onset=ONSET)
    metrics = _measure(bath)
    s = summarize(metrics, P20)
    assert s["r_total_mohm"] == pytest.approx(6.5, rel=0.02)
    assert s["rs_mohm"] is None and s["cm_pf"] is None and s["tau_ms"] is None
    assert not any(m.transient_detected for m in metrics)
    assert classify_phase(s) == PHASE_BATH

    seal = simulate_response(FS, 1.0, P20, rs_mohm=0.0, rm_mohm=1500.0, cm_pf=0.0,
                             holding_pa=-60.0, noise_pa=3.0, first_onset=ONSET)
    metrics = _measure(seal)
    s = summarize(metrics, P20)
    assert s["r_total_mohm"] == pytest.approx(1500.0, rel=0.15)
    assert s["holding_pa"] == pytest.approx(-60.0, abs=1.0)
    assert s["rs_mohm"] is None
    assert classify_phase(s) == PHASE_SEALED


def test_a_step_against_the_command_has_no_resistance():
    """指令と逆向きの電流 (配線・モードの間違い) から抵抗を作らない。符号も直さない。"""
    y = simulate_response(FS, 0.5, P20, rs_mohm=10.0, rm_mohm=0.0, cm_pf=0.0,
                          first_onset=ONSET)
    m = analyse_pulse(-y, FS, 1251, 1751, P20)
    assert m.r_total_mohm is None and m.rs_mohm is None
    assert m.delta_i_ss_pa == pytest.approx(-500.0)
    assert classify_phase(summarize([m], P20)) == PHASE_NONE


def test_a_seal_lost_in_the_noise_is_not_biased_to_a_low_resistance():
    """20 GΩ (0.25 pA) では 1 つずつの変化が負にもなる。捨てずに中央値を取る。"""
    y = simulate_response(FS, 200.0, P20, rs_mohm=0.0, rm_mohm=20000.0, cm_pf=0.0,
                          noise_pa=4.0, first_onset=ONSET)
    metrics = _measure(y)
    positive = [m.r_total_mohm for m in metrics if m.r_total_mohm is not None]
    assert len(positive) < 0.9 * len(metrics)
    assert np.median(positive) < 14000.0                       # 捨てると小さく出る
    assert summarize(metrics, P20)["r_total_mohm"] == pytest.approx(20000.0, rel=0.1)


def test_summary_of_nothing_is_none_not_zero():
    s = summarize([], P20)
    assert s["n_pulses"] == 0
    assert s["r_total_mohm"] is None
    assert classify_phase(s) == PHASE_NONE


def test_phase_thresholds_come_from_the_manual_where_they_exist():
    th = PhaseThresholds()
    assert th.seal_min_mohm == 1000.0      # patch-clamp manual "Giga seal" 17.
    assert th.rs_max_mohm == 35.0          # patch-clamp manual "Whole cell"
    assert classify_phase({"n_pulses": 5, "r_total_mohm": 120.0, "cm_pf": None}) == PHASE_APPROACH


# --- 平均 ------------------------------------------------------------------------

def _averages(y, n):
    averager = PulseAverager(FS, P20, n)
    sweeps = _sweeps(y)
    return sweeps, averager.feed(sweeps) + averager.finish()


def test_every_pulse_goes_into_one_average_without_gaps():
    y = _whole_cell(duration_s=5.0)
    sweeps, averages = _averages(y, 5)
    assert [a.n_pulses for a in averages] == [5] * 19 + [4]
    for a, b in zip(averages, averages[1:]):
        assert b.start_sample == a.end_sample
    a = averages[3]
    assert (a.start_sample, a.end_sample) == (15001, 20001)
    np.testing.assert_allclose(a.wave_pa, y[15001:20001].reshape(5, 1000).mean(axis=0))
    m = analyse_average(a, FS, P20)
    assert m.onset_idx == a.first_onset_idx == 15251
    assert m.r_total_mohm == pytest.approx(220.0, rel=0.03)
    assert m.cm_pf == pytest.approx(100.0, rel=0.05)


def test_the_average_keeps_the_noise_of_the_single_pulses():
    y = simulate_response(FS, 4.0, P20, rs_mohm=20.0, rm_mohm=200.0, cm_pf=100.0,
                          noise_pa=4.0, first_onset=ONSET)
    _, averages = _averages(y, 20)
    assert averages[0].noise_irms_pa == pytest.approx(IN_BAND * 4.0, rel=0.05)
    assert np.std(averages[0].wave_pa[110:240]) < 1.5


def test_averaging_refuses_a_wrong_count_and_a_wrong_frequency():
    with pytest.raises(ValueError, match="n_pulses"):
        PulseAverager(FS, P20, 0)
    _, averages = _averages(_whole_cell(duration_s=1.0), 5)
    with pytest.raises(ValueError, match="frequency_hz"):
        analyse_average(averages[0], FS, TestPulseParams(delta_v_mv=5.0, frequency_hz=50.0))


# --- 雑音 (Commander の Irms: 30 Hz〜5 kHz、4 次 Butterworth) -------------------------

def _irms(background, params=P20, pulses=5, **circuit):
    """パルスの応答に背景を足し、``pulses`` 個ごとの Irms を返す。"""
    circuit = {"rs_mohm": 5.0, "rm_mohm": 2.0, "cm_pf": 0.0, **circuit}
    first = sweep_shape(FS, params)[0] + 1
    y = background + simulate_response(FS, len(background) / FS, params, holding_pa=-50.0,
                                       first_onset=first, **circuit)
    waves = [s.wave_pa for s in PulseSweeps(FS, params, first).feed(y)]
    return np.array([baseline_irms_pa(waves[i:i + pulses], FS, params)
                     for i in range(0, len(waves) - pulses + 1, pulses)])


def _white(sd, seconds=20.0):
    return np.random.default_rng(5).normal(0.0, sd, int(seconds * FS))


def _sine(rms, hz, phase=0.0, seconds=20.0):
    t = np.arange(int(seconds * FS)) / FS
    return rms * np.sqrt(2.0) * np.sin(2 * np.pi * hz * t + phase)


def test_irms_has_the_bandwidth_of_the_commander():
    assert _irms(_white(4.0)).mean() == pytest.approx(IN_BAND * 4.0, rel=0.02)
    assert _irms(_sine(3.0, 1000.0)).mean() == pytest.approx(3.0, rel=0.02)
    assert _irms(_sine(3.0, 5000.0)).mean() == pytest.approx(3.0 * np.sqrt(0.5), rel=0.02)
    assert _irms(_sine(3.0, 9000.0)).max() < 0.05


@pytest.mark.parametrize("phase", np.arange(8) * np.pi / 8)
@pytest.mark.parametrize("hz", [5.0, 10.0, 20.0])
def test_irms_counts_the_mains_hum_whatever_its_phase(hz, phase):
    params = TestPulseParams(delta_v_mv=5.0, frequency_hz=hz)
    np.testing.assert_allclose(_irms(_sine(3.0, 50.0, phase), params), 3.0, rtol=0.01)


def test_irms_does_not_contain_the_command_pulse():
    background = _white(3.0)
    alone = _irms(background, rs_mohm=1e6, rm_mohm=1e6)       # 電流に出ないパルス
    pipette = _irms(background)                                # 7 MOhm: 約 700 pA のステップ
    cell = _irms(background, rs_mohm=20.0, rm_mohm=200.0, cm_pf=100.0)
    np.testing.assert_allclose(pipette, alone, rtol=1e-3)
    np.testing.assert_allclose(cell, alone, rtol=0.01)


def test_a_slow_drift_does_not_grow_with_the_number_of_pulses():
    drift = 20.0 * np.arange(int(20.0 * FS)) / FS              # 20 pA/s
    still, few, many = (_irms(_white(3.0), pulses=5), _irms(_white(3.0) + drift, pulses=5),
                        _irms(_white(3.0) + drift, pulses=100))
    assert few.mean() == pytest.approx(still.mean(), rel=0.05)
    assert many.mean() == pytest.approx(still.mean(), rel=0.05)


def test_the_noise_window_ends_before_the_pulse_and_spans_the_mains():
    assert noise_window(FS, P20) == (44, 244)                  # 10 ms = 50 Hz の半周期
    assert noise_window(FS, TestPulseParams(5.0, 10.0)) == (94, 494)       # 20 ms = 1 周期
    assert noise_window(FS, TestPulseParams(5.0, 50.0)) == (40, 94)        # どちらも入らない


def test_irms_needs_sampling_above_twice_the_band():
    with pytest.raises(ValueError, match="sampling above 10000 Hz"):
        PulseAverager(10000.0, P20, 5)


def _meter(y, chunk=5000):
    meter = IrmsMeter(FS)
    return [meter.feed(y[i:i + chunk]) for i in range(0, len(y), chunk)]


@pytest.mark.parametrize("hz, expected", [(1.0, 0.0), (30.0, np.sqrt(0.5)), (50.0, 0.992),
                                          (1000.0, 1.0), (5000.0, np.sqrt(0.5)), (9000.0, 0.0)])
def test_the_meter_has_the_band_of_the_commander(hz, expected):
    y = -300.0 + _sine(3.0, hz, phase=0.7)                      # holding は入らない
    later = np.array(_meter(y)[4:])
    assert np.sqrt(np.mean(later ** 2)) == pytest.approx(3.0 * expected, abs=0.03)


def test_the_meter_does_not_depend_on_the_chunks():
    y = -300.0 + _white(3.0, 2.0)
    once, many = _meter(y, len(y)), _meter(y, 500)
    assert many[:8] == [None] * 8                               # 0.2 s は値を出さない
    assert np.sqrt(np.mean(np.square(many[8:]))) == pytest.approx(once[0])
    assert once[0] == pytest.approx(IN_BAND * 3.0, rel=0.03)


def test_the_first_value_is_free_of_the_transient_of_the_last_pulse():
    t = np.arange(5000) / FS
    quiet = _white(3.0, 0.25)
    pulse_tail = 250.0 * np.exp(-t / 5e-3)                      # tau 5 ms
    assert _meter(quiet + pulse_tail)[0] == pytest.approx(_meter(quiet)[0], rel=0.01)
