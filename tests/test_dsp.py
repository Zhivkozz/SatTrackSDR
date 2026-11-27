"""DSP chain and SDR receiver on synthetic IQ (no hardware)."""

import ctypes
import wave

import numpy as np
import pytest

from sattrack_sdr import dsp
from sattrack_sdr.radio.sdr import SdrReceiver, SimSource
from sattrack_sdr.recorder import SdrRecorder


def tone(audio, fs=dsp.AUDIO_RATE):
    """(frequency of the strongest component, RMS dBFS) of the second half."""
    a = audio[len(audio) // 2:]
    sp = np.abs(np.fft.rfft(a * np.hanning(len(a))))
    return np.fft.rfftfreq(len(a), 1 / fs)[np.argmax(sp)], 20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12)


def feed(rx, x, block=2880):
    return np.concatenate([rx.process_iq(x[i:i + block]) for i in range(0, len(x), block)])


def baseband(rx, sig, seconds=1.0, noise=1e-3, seed=0):
    """`sig(t)` placed at the receiver's frequency, as raw IQ around the LO."""
    rng = np.random.default_rng(seed)
    n = int(dsp.IQ_RATE * seconds)
    t = np.arange(n) / dsp.IQ_RATE
    x = sig(t) * np.exp(2j * np.pi * (rx.freq - rx.lo_hz) * t)
    return (x + noise * (rng.normal(size=n) + 1j * rng.normal(size=n))).astype(np.complex64)


def test_stream_fir_matches_one_shot_convolution():
    rng = np.random.default_rng(1)
    x = (rng.normal(size=5000) + 1j * rng.normal(size=5000)).astype(np.complex64)
    taps = dsp.lowpass_taps(10_000, dsp.IQ_RATE, 8_000)
    ref = np.convolve(x, taps)[:len(x)][::6]
    f = dsp.StreamFir(taps, 6)
    out = np.concatenate([f.process(x[a:b]) for a, b in ((0, 7), (7, 1000), (1000, 1001), (1001, 5000))])
    assert np.allclose(out, ref, atol=1e-5)


def test_fm_end_to_end_with_doppler_offset_and_snr():
    src = SimSource(signal_hz=145_803_210, snr_db=20, realtime=False)
    rx = SdrReceiver(src)
    rx.set_freq(145_803_210)
    src.lo_hz = rx.lo_hz
    audio = np.concatenate([rx.process_iq(src.block(2880)) for _ in range(100)])
    f, level = tone(audio)
    assert f == pytest.approx(1000, abs=5)
    assert -25 < level < -3
    assert rx.read_smeter() == pytest.approx(20, abs=3)


def test_fm_without_signal_has_low_snr():
    src = SimSource(signal_hz=None, realtime=False)
    rx = SdrReceiver(src)
    src.lo_hz = rx.lo_hz
    for _ in range(100):
        rx.process_iq(src.block(2880))
    assert rx.read_smeter() < 3


@pytest.mark.parametrize("mode,sig,expect_hz", [
    ("USB", lambda t: 0.01 * np.exp(2j * np.pi * 1500 * t), 1500),
    ("LSB", lambda t: 0.01 * np.exp(-2j * np.pi * 1200 * t), 1200),
    ("CW", lambda t: 0.01 * np.ones_like(t), 700),
    ("CW-L", lambda t: 0.01 * np.ones_like(t), 700),
    ("AM", lambda t: 0.01 * (1 + 0.5 * np.cos(2 * np.pi * 800 * t)), 800),
])
def test_demodulators_give_the_expected_tone(mode, sig, expect_hz):
    rx = SdrReceiver(SimSource(realtime=False))
    rx.set_freq(145_900_000)
    rx.set_mode(mode)
    f, level = tone(feed(rx, baseband(rx, sig)))
    assert f == pytest.approx(expect_hz, abs=5)
    assert level > -25
    assert rx.read_smeter() > 25


def test_usb_rejects_the_lower_sideband():
    rx = SdrReceiver(SimSource(realtime=False))
    rx.set_mode("USB")
    feed(rx, baseband(rx, lambda t: 0.01 * np.exp(-2j * np.pi * 1500 * t)))
    assert rx.read_smeter() < 3


def test_set_freq_moves_the_lo_only_on_large_jumps():
    rx = SdrReceiver(SimSource(realtime=False))
    rx.set_freq(145_800_000)
    lo = rx.lo_hz
    rx.set_freq(145_810_000)                 # Doppler-size step: NCO only
    assert rx.lo_hz == lo and rx.nco.freq_hz == pytest.approx(145_810_000 - lo)
    rx.set_freq(437_000_000)                 # another band: the LO follows
    assert rx.lo_hz == 437_000_000 + rx.lo_offset_hz
    with pytest.raises(ValueError):
        rx.set_mode("PSK")


def test_recorder_writes_48k_wav_from_the_running_receiver(tmp_path):
    src = SimSource(signal_hz=145_800_000, snr_db=20, realtime=False)
    rx = SdrReceiver(src)
    rx.set_freq(145_800_000)
    rec = SdrRecorder(rx, save_iq=True)
    rx.open()
    try:
        rec.start(tmp_path / "p.wav")
        import time
        time.sleep(0.5)
    finally:
        rec.stop()
        rx.close()
    with wave.open(str(tmp_path / "p.wav")) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48000, 1, 2)
        assert w.getnframes() > 48000 * 0.2
    with wave.open(str(tmp_path / "p_iq.wav")) as w:
        assert (w.getframerate(), w.getnchannels()) == (48000, 2)


def test_sdrplay_struct_layout_matches_the_c_headers():
    from sattrack_sdr.radio import sdrplay as S
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        pytest.skip("layout checked for 64-bit only")
    assert ctypes.sizeof(S.DeviceT) == 96
    assert S.DeviceT.dev.offset == 88
    assert S.DevParamsT.fsFreq.offset == 8
    assert S.TunerParamsT.rfFreq.offset == 40           # 3 enums + GainT (24), double-aligned
    assert S.RxChannelParamsT.ctrlParams.offset == ctypes.sizeof(S.TunerParamsT)
    assert ctypes.sizeof(S.CallbackFnsT) == 24
