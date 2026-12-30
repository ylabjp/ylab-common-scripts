"""seal test (テストパルス) の位置決めと Rs / Rm / Cm の測定。

期待値は :func:`simulate_response` の回路の **真値** で、測り方の精度 (フィルタで
削れたピーク、定常に届かない 50 Hz) が許す幅を見ている。
"""
from __future__ import annotations

import numpy as np
import pytest

from ylabcommon.ephys import test_pulse
from ylabcommon.ephys.test_pulse import (
    PHASE_APPROACH,
    PHASE_BATH,
    PHASE_NONE,
    PHASE_SEALED,
    PHASE_WHOLE_CELL,
    PhaseThresholds,
    TestPulseParams,
    PulseAverager,
    TestPulseTracker,
    analyse_average,
    analyse_pulse,
    analyse_trace,
    classify_phase,
    fold_profile,
    locate_pulses,
    simulate_response,
    summarize,
)

FS = 20000.0
P20 = TestPulseParams(delta_v_mv=5.0, frequency_hz=20.0)


def _whole_cell(duration_s=1.0, phase=0.37, noise=3.0, params=P20, **kw):
    kw.setdefault("rs_mohm", 20.0)
    kw.setdefault("rm_mohm", 200.0)
    kw.setdefault("cm_pf", 100.0)
    kw.setdefault("holding_pa", -50.0)
    return simulate_response(FS, duration_s, params, noise_pa=noise, filter_tau_ms=0.05,
                             phase=phase, **kw)


# --- 位置決め ------------------------------------------------------------------

def test_locate_finds_every_pulse_at_the_right_phase():
    y = _whole_cell()
    w = locate_pulses(y, FS, P20)
    assert len(w) == 20                     # 1 s @ 20 Hz
    # phase 0.37 x 1000 標本 = 370 から 1000 ごと
    np.testing.assert_array_equal(w.onsets, 370 + 1000 * np.arange(20))
    assert w.measured_period_ms == pytest.approx(50.0, abs=0.1)
    assert w.edge_resolved.all()


def test_locate_returns_nothing_on_noise():
    y = np.random.default_rng(1).normal(0.0, 3.0, 20000)
    w = locate_pulses(y, FS, P20)
    assert len(w) == 0
    assert w.step_snr < P20.min_step_snr


def test_locate_works_on_a_giga_seal_step_of_a_few_pa():
    """seal 中のステップ (5 mV / 1.5 GΩ = 3.3 pA) は 1 標本では雑音に埋もれるが、
    折り畳めば位相が取れる。立ち上がりは微分では見えないので周期は測れない。"""
    y = simulate_response(FS, 1.0, P20, rs_mohm=0.0, rm_mohm=1500.0, cm_pf=0.0,
                          holding_pa=-60.0, noise_pa=3.0, phase=0.2)
    w = locate_pulses(y, FS, P20)
    assert len(w) == 20
    assert np.abs(w.onsets - (200 + 1000 * np.arange(20))).max() <= 3
    assert w.measured_period_ms is None
    assert not w.edge_resolved.any()


def test_locate_refuses_a_zero_step_and_a_negative_frequency():
    y = _whole_cell()
    with pytest.raises(ValueError):
        locate_pulses(y, FS, TestPulseParams(delta_v_mv=0.0, frequency_hz=20.0))
    with pytest.raises(ValueError):
        locate_pulses(y, FS, TestPulseParams(delta_v_mv=5.0, frequency_hz=0.0))


def test_fold_profile_keeps_the_square_shape():
    y = simulate_response(FS, 0.5, P20, rs_mohm=10.0, rm_mohm=0.0, cm_pf=0.0, phase=0.0)
    profile, counts = fold_profile(y, FS, 20.0)
    assert profile.shape == (1000,)
    assert counts.min() == 10
    assert profile[:500].mean() == pytest.approx(500.0, abs=1e-6)   # 5 mV / 10 MΩ
    assert profile[500:].mean() == pytest.approx(0.0, abs=1e-6)


# --- 測定 ----------------------------------------------------------------------

def test_whole_cell_values_match_the_circuit():
    y = _whole_cell()
    metrics, _ = analyse_trace(y, FS, P20)
    s = summarize(metrics)
    assert s["n_pulses"] == 20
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
    y = simulate_response(FS, 1.0, p, noise_pa=3.0, filter_tau_ms=0.05, phase=0.1,
                          rs_mohm=30.0, rm_mohm=400.0, cm_pf=60.0, holding_pa=-50.0)
    metrics, w = analyse_trace(y, FS, p)
    # 50 発のうち最初の 1 発は、ベースライン (直前の半周期) が配列の外なので測らない。
    assert len(w) == 50 and len(metrics) == 49
    assert w.measured_period_ms == pytest.approx(20.0, abs=0.1)
    s = summarize(metrics)
    assert s["holding_pa"] == pytest.approx(-50.0, abs=2.0)
    assert s["cm_pf"] == pytest.approx(60.0, rel=0.08)
    assert s["rs_extrapolated_mohm"] == pytest.approx(30.0, rel=0.08)
    # 10 ms のパルスでは定常に届ききらないので R_total は小さめに出る
    # (手順書が「Rs が大きいときは 20 Hz」と言う理由)。真値 430 MΩ。
    assert 330.0 < s["r_total_mohm"] <= 430.0


def test_bath_and_seal_report_no_rs_or_cm():
    """過渡の無い応答に Rs と Cm は無い。雑音の最大値から作った数字を出さない。"""
    bath = simulate_response(FS, 1.0, P20, rs_mohm=6.5, rm_mohm=0.0, cm_pf=0.0,
                             noise_pa=3.0, phase=0.5)
    metrics, _ = analyse_trace(bath, FS, P20)
    s = summarize(metrics)
    assert s["r_total_mohm"] == pytest.approx(6.5, rel=0.02)
    assert s["rs_mohm"] is None and s["cm_pf"] is None and s["tau_ms"] is None
    assert not any(m.transient_detected for m in metrics)
    assert classify_phase(s) == PHASE_BATH

    seal = simulate_response(FS, 1.0, P20, rs_mohm=0.0, rm_mohm=1500.0, cm_pf=0.0,
                             holding_pa=-60.0, noise_pa=3.0, phase=0.2)
    metrics, _ = analyse_trace(seal, FS, P20)
    s = summarize(metrics)
    assert s["r_total_mohm"] == pytest.approx(1500.0, rel=0.15)
    assert s["holding_pa"] == pytest.approx(-60.0, abs=1.0)
    assert s["rs_mohm"] is None
    assert classify_phase(s) == PHASE_SEALED


def test_wrong_sign_setting_gives_no_pulse_metrics():
    """符号が逆の設定では ΔI が負になる。符号を黙って直さず、そのパルスは測らない。"""
    y = simulate_response(FS, 0.5, P20, rs_mohm=10.0, rm_mohm=0.0, cm_pf=0.0, phase=0.0)
    wrong = TestPulseParams(delta_v_mv=-5.0, frequency_hz=20.0)
    # 対称な方形波では、位置決めは符号に合わせて半周期を選び直してしまう (どちらの
    # 半周期も「ステップ」である) ので、ここでは **本来のパルスの窓** y[1000:1500]
    # (電流が高い側) を逆符号で測り、None になることを直接見る。
    assert analyse_pulse(y, FS, 1000, 1500, P20) is not None
    assert analyse_pulse(y, FS, 1000, 1500, wrong) is None


def test_summary_of_nothing_is_none_not_zero():
    s = summarize([])
    assert s["n_pulses"] == 0
    assert s["r_total_mohm"] is None
    assert classify_phase(s) == PHASE_NONE


def test_phase_thresholds_come_from_the_manual_where_they_exist():
    th = PhaseThresholds()
    assert th.seal_min_mohm == 1000.0      # patch-clamp manual "Giga seal" 17.
    assert th.rs_max_mohm == 35.0          # patch-clamp manual "Whole cell"
    assert classify_phase({"n_pulses": 5, "r_total_mohm": 120.0, "cm_pf": None}) == PHASE_APPROACH


# --- チャンクで渡す (リアルタイム) ----------------------------------------------

def test_tracker_counts_each_pulse_once_across_chunk_boundaries():
    y = _whole_cell(duration_s=2.0)
    tracker = TestPulseTracker(FS, P20)
    got = []
    for c in range(8):                      # 250 ms ずつ (取得側の REFRESH と同じ)
        got += tracker.feed(y[c * 5000:(c + 1) * 5000])
    assert tracker.samples_seen == 40000
    onsets = [m.onset_idx for m in got]
    assert onsets == sorted(set(onsets))
    assert onsets == [370 + 1000 * k for k in range(40)]
    assert summarize(got)["cm_pf"] == pytest.approx(100.0, rel=0.05)


def _chunks_with_pulses(y, params=P20):
    tracker = TestPulseTracker(FS, params)
    return [bool(tracker.feed(y[i:i + 5000])) for i in range(0, y.shape[0], 5000)]


def _seal(g_ohm, seconds, seed, noise_pa=4.0):
    """膜の容量の無い、小さいステップだけの波形 (5 mV)。"""
    t = np.arange(int(seconds * FS)) + 333
    step = 5.0 / g_ohm * ((t % 1000) < 500)
    return np.random.default_rng(seed).normal(-10.0, noise_pa, t.shape[0]) + step


def test_noise_is_rarely_taken_for_a_pulse(monkeypatch):
    """1 つのチャンクだけで決めると 0.5 % が通る。前のチャンクと位相を照らして減らす。"""
    y = np.random.default_rng(120).normal(-60.0, 4.0, 5000 * 4000)
    with_history = sum(_chunks_with_pulses(y))
    monkeypatch.setattr(test_pulse, "CONFIDENT_STEP_SNR", 0.0)
    alone = sum(_chunks_with_pulses(y))
    assert alone >= 10                                  # 模擬が、照らす前の誤りを含んでいる
    assert with_history <= alone / 5


def test_a_10_gohm_seal_is_still_followed(monkeypatch):
    y = _seal(10.0, 100.0, seed=5)
    kept = sum(_chunks_with_pulses(y))
    monkeypatch.setattr(test_pulse, "CONFIDENT_STEP_SNR", 0.0)
    assert kept >= 0.95 * sum(_chunks_with_pulses(y)) > 200


def test_a_step_that_starts_small_is_returned_after_a_second():
    y = np.concatenate([np.random.default_rng(3).normal(-10.0, 1.0, 20000),
                        _seal(1.0, 1.0, seed=4, noise_pa=1.0)])
    assert all(_chunks_with_pulses(y)[5:])              # はっきりしたステップは待たない
    late = _chunks_with_pulses(_seal(8.0, 5.0, seed=6))
    assert sum(late[4:]) >= 12


def test_tracker_is_silent_before_the_test_pulse_starts():
    tracker = TestPulseTracker(FS, P20)
    quiet = np.random.default_rng(2).normal(-50.0, 3.0, 5000)
    assert tracker.feed(quiet) == []
    assert tracker.feed(quiet) == []
    y = _whole_cell(duration_s=0.5)
    got = tracker.feed(y[:5000]) + tracker.feed(y[5000:])
    assert len(got) == 10
    assert all(m.onset_idx >= 10000 for m in got)


# --- 取りこぼしと平均 --------------------------------------------------------

@pytest.mark.parametrize("phase", np.arange(0.0, 1.0, 0.05))
def test_tracker_measures_the_pulses_that_end_in_the_next_chunk(phase):
    """どの位相でも、チャンクの境目にかかったパルスを落とさず、二重にも数えない。"""
    y = _whole_cell(duration_s=5.0, phase=float(phase))
    tracker = TestPulseTracker(FS, P20)
    onsets = [m.onset_idx for c in range(20) for m in tracker.feed(y[c * 5000:(c + 1) * 5000])]
    assert 98 <= len(onsets) <= 100          # 100 周期。両端は左右が欠けると測れない
    assert np.all(np.abs(np.diff(onsets) - 1000) <= 12)


def _averages(y, n, chunk=5000):
    tracker, averager = TestPulseTracker(FS, P20), PulseAverager(FS, P20, n)
    pulses, out = [], []
    for lo in range(0, y.shape[0], chunk):
        got = tracker.feed(y[lo:lo + chunk])
        pulses += got
        out += averager.feed(y[lo:lo + chunk], got)
    return pulses, out + averager.finish()


@pytest.mark.parametrize("phase", [0.0, 0.3, 0.7, 0.95])
def test_every_pulse_goes_into_one_average(phase):
    y = _whole_cell(duration_s=5.0, phase=phase)
    pulses, averages = _averages(y, 5)
    # 端の 1 つは、1 周期ぶんが揃わなければ入らない
    assert len(pulses) - 2 <= sum(a.n_pulses for a in averages) <= len(pulses)
    assert [a.n_pulses for a in averages[:-1]] == [5] * (len(averages) - 1)
    for a, b in zip(averages, averages[1:]):
        assert abs(b.start_sample - a.end_sample) <= 12        # 隙間なく続く
    a = averages[3]
    cut = [y[o - 250:o + 750] for o in (p.onset_idx for p in pulses)
           if a.first_onset_idx <= o <= a.last_onset_idx]
    np.testing.assert_allclose(a.wave_pa, np.mean(cut, axis=0))
    m = analyse_average(a, FS, P20)
    assert m.onset_idx == a.first_onset_idx
    assert m.r_total_mohm == pytest.approx(220.0, rel=0.03)
    assert m.cm_pf == pytest.approx(100.0, rel=0.05)


def test_an_average_does_not_span_a_break_in_the_pulses():
    on = _whole_cell(duration_s=1.0)
    quiet = np.random.default_rng(3).normal(-50.0, 3.0, 20000)
    _, averages = _averages(np.concatenate([on, quiet, on]), 200)
    # 途切れで閉じる (設定の 200 個を待たない)。境目はチャンク 1 つの粗さで決まる
    assert len(averages) == 2
    assert averages[0].end_sample <= 20000 + 5000 + 1000
    assert averages[1].start_sample >= 40000 - 5000 - 1000


def test_a_missed_pulse_does_not_close_the_average():
    y = _whole_cell(duration_s=2.0)
    pulses, _ = analyse_trace(y, FS, P20)
    averager = PulseAverager(FS, P20, 10)
    averages = averager.feed(y, [p for i, p in enumerate(pulses) if i not in (4, 5)])
    assert [a.n_pulses for a in averages] == [10, 10, 10]
    assert averages[0].last_onset_idx - averages[0].first_onset_idx == 11 * 1000


def test_the_average_keeps_the_noise_of_the_single_pulses():
    y = simulate_response(FS, 4.0, P20, rs_mohm=20.0, rm_mohm=200.0, cm_pf=100.0,
                          noise_pa=4.0, phase=0.3)
    _, averages = _averages(y, 20)
    assert averages[0].noise_irms_pa == pytest.approx(4.0, rel=0.05)
    assert np.std(averages[0].wave_pa[110:240]) < 1.5


def test_averaging_refuses_a_wrong_count_and_a_wrong_frequency():
    with pytest.raises(ValueError, match="n_pulses"):
        PulseAverager(FS, P20, 0)
    _, averages = _averages(_whole_cell(duration_s=1.0), 5)
    with pytest.raises(ValueError, match="frequency_hz"):
        analyse_average(averages[0], FS, TestPulseParams(delta_v_mv=5.0, frequency_hz=50.0))
