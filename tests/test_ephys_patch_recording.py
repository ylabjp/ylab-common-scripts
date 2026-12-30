"""patch-clamp mode の記録の形: 書いたものがそのまま読め、既存の読み口でも開けること。"""
from __future__ import annotations

import math

import h5py
import numpy as np
import pytest

from ylabcommon.ephys.patch_recording import (
    PATCH_GROUP,
    PULSE_COLUMNS,
    TRAIN_GROUP,
    WRITING_SUFFIX,
    PatchRecording,
    PatchSessionWriter,
)
from ylabcommon.ephys.raw_trace import RawRecording
from ylabcommon.ephys.recording import describe, list_groups, open_recording
from ylabcommon.ephys.test_pulse import (
    TestPulseParams,
    PulseAverager,
    PulseSweeps,
    analyse_sweep,
    simulate_response,
    sweep_shape,
)

FS = 20000.0


def _write_session(path, n_chunks=4, with_video=True):
    params = TestPulseParams(delta_v_mv=5.0, frequency_hz=20.0)
    y = simulate_response(FS, 0.25 * n_chunks, params, rs_mohm=20.0, rm_mohm=200.0,
                          cm_pf=100.0, holding_pa=-50.0, noise_pa=2.0, first_onset=251)
    attrs = {"camera_id": "EMU0", "fps": 20, "width": 64, "height": 48, "bit_depth": 12,
             "test_pulse_mv": 5.0, "test_pulse_hz": 20.0, "stem": "cell01",
             "video_file": "x.avi" if with_video else "",
             "test_pulse_params": params.as_record()}
    w = PatchSessionWriter(path, FS, 1000.0, attrs=attrs)
    w.set_sync_origin(ai_start_perf_s=100.0, ai_start_unix_s=1.7e9)
    sweeps = PulseSweeps(FS, params, 251)
    frame_index = 0
    for c in range(n_chunks):
        chunk = y[c * 5000:(c + 1) * 5000]
        w.append_current(chunk, chunk_end_perf_s=100.0 + 0.25 * (c + 1))
        w.append_pulses([analyse_sweep(s, FS, params) for s in sweeps.feed(chunk)])
        for k in range(5):                      # 20 fps -> 5 frames per 250 ms
            t = 100.0 + 0.25 * c + 0.05 * k
            idx = w.append_frame(perf_s=t, unix_s=1.7e9 + (t - 100.0),
                                 frame_count=frame_index + 1, hw_ns=None if k == 0 else 1000 * k,
                                 video_index=frame_index)
            assert idx == frame_index
            w.append_tip(idx, 10.0 + k, 20.0, None, 0.5)
            frame_index += 1
    w.append_tip(frame_index - 1, None, None, None, None)
    w.add_event(100.4, 8000, "dimple", "light positive pressure")
    w.set_target_cell(30.0, 25.0, 100.1)
    return w, y


def test_round_trip(tmp_path):
    path = tmp_path / "20260101-000000-patch-cell01.h5"
    w, y = _write_session(path)
    assert (tmp_path / (path.name + WRITING_SUFFIX)).exists()
    final = w.close()
    assert final == path and path.exists()
    assert not (tmp_path / (path.name + WRITING_SUFFIX)).exists()

    rec = PatchRecording.open(path)
    assert rec.n_samples == 20000
    np.testing.assert_allclose(rec.current_pa, y, atol=1e-3)   # float32 で書く
    assert rec.sampling_rate_hz == FS
    assert rec.n_frames == 20
    assert rec.attrs["camera_id"] == "EMU0"
    assert rec.attrs["test_pulse_params"]        # json 文字列として残る
    assert rec.video_path == tmp_path / "x.avi"
    assert rec.sync["ai_start_perf_s"] == 100.0
    assert list(rec.sync["chunk_end_sample"]) == [5000, 10000, 15000, 20000]
    # フレーム -> 標本: perf_s の差 x fs
    idx = rec.frame_sample_index()
    assert idx[0] == 0 and idx[1] == 1000 and idx[-1] == 19000
    assert rec.frame_at_sample(1020) == 1
    # hw_ns が無いフレームは -1
    assert rec.camera["frame_hw_ns"][0] == -1 and rec.camera["frame_hw_ns"][1] == 1000
    # seal test の表
    assert set(PULSE_COLUMNS) <= set(rec.test_pulse)
    n_pulses = rec.test_pulse["onset_idx"].shape[0]
    assert n_pulses == 19                 # 1 s @ 20 Hz。最後の 1 周期は揃わない
    assert rec.test_pulse["transient_detected"].dtype == np.uint8
    assert np.all(rec.test_pulse["transient_detected"] == 1)
    assert np.median(rec.test_pulse["cm_pf"]) == pytest.approx(100.0, rel=0.06)
    # 先端: None は NaN
    assert rec.tip["x_px"].shape[0] == 21
    assert math.isnan(rec.tip["x_px"][-1]) and rec.tip["x_px"][0] == 10.0
    assert rec.events == [{"perf_s": 100.4, "sample": 8000, "label": "dimple",
                           "note": "light positive pressure"}]
    assert rec.target_cell == {"x_px": 30.0, "y_px": 25.0, "perf_s": 100.1}
    d = rec.describe()
    assert d["n_pulses"] == 19 and d["n_frames"] == 20 and d["n_tip_estimates"] == 20
    assert d["frame_interval_ms_median"] == pytest.approx(50.0)
    assert d["video_present"] is False


def test_existing_readers_open_the_current_as_one_train(tmp_path):
    """viewer / scli info / RawRecording が /patch を train と間違えないこと。"""
    path = tmp_path / "s.h5"
    w, y = _write_session(path, n_chunks=2)
    w.close()
    assert list_groups(path) == [TRAIN_GROUP]
    rec = open_recording(path)
    assert rec.n_trains == 1
    assert rec.samples_per_train == 10000
    assert rec.config_name == "patch-clamp-mode"
    assert describe(rec)["duration_s"] == pytest.approx(0.5)
    np.testing.assert_allclose(rec.values(0), y, atol=1e-3)
    with h5py.File(path, "r") as f:
        assert PATCH_GROUP in f


def test_unfinished_recording_stays_readable_under_writing_name(tmp_path):
    path = tmp_path / "s.h5"
    w, y = _write_session(path, n_chunks=2)
    w.flush()
    w.abort()
    writing = tmp_path / ("s.h5" + WRITING_SUFFIX)
    assert writing.exists() and not path.exists()
    rec = PatchRecording.open(writing)
    assert rec.n_samples == 10000
    # train_sample_number が無いので全長を 1 train とみなす
    raw = RawRecording.open(writing, TRAIN_GROUP)
    assert raw.n_trains == 1 and raw.samples_per_train == 10000


def test_is_patch_file_and_refusals(tmp_path):
    plain = tmp_path / "plain.h5"
    with h5py.File(plain, "w") as f:
        g = f.create_group(TRAIN_GROUP)
        g.create_dataset("data", data=np.zeros((1, 10), dtype=np.float32))
        g.create_group("param").create_dataset("sampling_rate_in_kHz", data=20)
    assert not PatchRecording.is_patch_file(plain)
    with pytest.raises(ValueError):
        PatchRecording.open(plain)
    with pytest.raises(FileNotFoundError):
        PatchRecording.open(tmp_path / "missing.h5")
    path = tmp_path / "s.h5"
    _write_session(path, n_chunks=1)[0].close()
    assert PatchRecording.is_patch_file(path)


# --- 平均だけの記録 -----------------------------------------------------------

def _write_averages(path, raw=False):
    """3 s、20 fps。平均は 1 s 目から後ろだけ (どの平均にも入らない時刻を作る)。"""
    params = TestPulseParams(delta_v_mv=5.0, frequency_hz=20.0)
    y = simulate_response(FS, 3.0, params, rs_mohm=20.0, rm_mohm=200.0, cm_pf=100.0,
                          holding_pa=-50.0, noise_pa=2.0, first_onset=251)
    w = PatchSessionWriter(path, FS, 1000.0, store_raw=raw)
    w.set_sync_origin(100.0, 1.7e9)
    sweeps, averager = PulseSweeps(FS, params, 251), PulseAverager(FS, params, 5)
    w.set_averaging(sweep_shape(FS, params)[0], averager.n_pulses)
    for c in range(12):
        chunk = y[c * 5000:(c + 1) * 5000]
        ready = sweeps.feed(chunk)
        w.append_current(chunk, 100.25 + 0.25 * c)
        w.append_pulses([analyse_sweep(s, FS, params) for s in ready])
        w.append_averages(averager.feed([s for s in ready if s.onset_idx > 20000]))
        for k in range(5):
            w.append_frame(100.0 + 0.25 * c + 0.05 * k, 0.0, 1, None, c * 5 + k)
    w.append_averages(averager.finish())
    return w, y


def test_averages_replace_the_time_series_and_map_to_the_video(tmp_path):
    path = tmp_path / "s.h5"
    w, y = _write_averages(path)
    w.close()
    assert list_groups(path) == []                     # 時系列は無い。あるふりをしない
    rec = PatchRecording.open(path)
    assert rec.current_pa is None
    assert rec.n_samples == 60000 and rec.duration_s == pytest.approx(3.0)
    assert rec.pulses_per_average == 5
    first = rec.averages[0]
    assert first.wave_pa.shape == (1000,) and first.n_pulses == 5
    cut = [y[o - 250:o + 750] for o in rec.test_pulse["onset_idx"]
           if first.first_onset_idx <= o <= first.last_onset_idx]
    np.testing.assert_allclose(first.wave_pa, np.mean(cut, axis=0), atol=1e-3)
    # フレーム ↔ 平均: 標本の範囲から計算する
    at = rec.average_at_frame()
    samples = rec.frame_sample_index()
    for frame, k in enumerate(at):
        inside = [i for i, a in enumerate(rec.averages)
                  if a.start_sample <= samples[frame] < a.end_sample]
        assert inside == ([] if k < 0 else [k])
    assert np.all(at[:20] == -1) and at[25] >= 0       # 平均の前はどの平均でもない
    assert rec.frames_of_average(1).shape[0] == 5      # 250 ms に 20 fps
    # 平均に入らない区間も要約は残る
    s = rec.current_summary
    assert s["start_sample"].shape[0] == 12
    np.testing.assert_allclose(s["mean_pa"][5], y[25000:30000].mean(), atol=1e-3)
    np.testing.assert_allclose(s["irms_pa"][5], y[25000:30000].std(), atol=1e-3)
    np.testing.assert_allclose(s["min_pa"][5], y[25000:30000].min(), atol=1e-3)
    np.testing.assert_allclose(s["max_pa"][5], y[25000:30000].max(), atol=1e-3)
    d = rec.describe()
    assert d["raw_saved"] is False and d["n_averages"] == len(rec.averages)


def test_the_time_series_can_be_kept_beside_the_averages(tmp_path):
    path = tmp_path / "s.h5"
    w, y = _write_averages(path, raw=True)
    w.close()
    rec = PatchRecording.open(path)
    np.testing.assert_allclose(rec.current_pa, y, atol=1e-3)
    assert rec.averages and rec.describe()["raw_saved"] is True
    np.testing.assert_allclose(open_recording(path).values(0), y, atol=1e-3)


def test_an_unfinished_recording_of_averages_is_readable(tmp_path):
    w, _ = _write_averages(tmp_path / "s.h5")
    w.abort()
    rec = PatchRecording.open(tmp_path / ("s.h5" + WRITING_SUFFIX))
    assert rec.n_samples == 60000 and rec.averages


def test_tables_alone_are_enough_to_reach_one_waveform(tmp_path):
    """推移だけ読んで開き、時刻から 1 本だけ波形を取る。"""
    path = tmp_path / "s.h5"
    w, _ = _write_averages(path, raw=True)
    w.close()
    whole = PatchRecording.open(path)
    rec = PatchRecording.open(path, waveforms=False)
    assert rec.current_pa is None and rec.average_waves is None and rec.raw_saved
    assert rec.n_samples == 60000 and rec.n_averages == whole.n_averages
    k = rec.average_at_sample(27000)
    one = rec.average(k)
    assert one.start_sample <= 27000 < one.end_sample
    np.testing.assert_array_equal(one.wave_pa, whole.averages[k].wave_pa)
    assert one.n_pulses == whole.averages[k].n_pulses
    assert rec.average_at_sample(7000) is None          # どの平均にも入らない
    with pytest.raises(IndexError):
        rec.average(rec.n_averages)
    # 時間軸は立ち上がりが 0
    t = rec.average_time_ms()
    np.testing.assert_array_equal(t, whole.average_time_ms())
    assert t.shape == one.wave_pa.shape
    assert t[sweep_shape(FS, TestPulseParams(delta_v_mv=5.0, frequency_hz=20.0))[0]] == 0.0


def test_another_schema_is_refused(tmp_path):
    path = tmp_path / "s.h5"
    w, _ = _write_session(path, n_chunks=2)
    w.close()
    with h5py.File(path, "a") as f:
        f[PATCH_GROUP].attrs["schema_version"] = 1
    with pytest.raises(ValueError, match="patch schema 1"):
        PatchRecording.open(path)

