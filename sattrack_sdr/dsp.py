"""Streaming DSP for the SDR receiver: filters, mixing and demodulators (numpy only).

Signal chain (see sattrack_sdr.radio.sdr):

    RSP1B 2.304 MS/s, decimated by 8 in the API  ->  288 kS/s complex IQ
    NCO (LO offset + Doppler)  ->  low-pass + decimate by 6  ->  48 kS/s complex
    mode demodulator (FM / AM / SSB / CW)  ->  48 kHz real audio  ->  WAV

Every block keeps its state between calls, so audio is continuous no matter how
the input is split into blocks. Filters are FIR, applied with FFT overlap-save.
"""

from __future__ import annotations

import math

import numpy as np

# Fixed rates of the chain. 2.304 MHz / 8 / 6 = 48 kHz exactly.
HW_SAMPLE_RATE = 2_304_000
HW_DECIMATION = 8
IQ_RATE = HW_SAMPLE_RATE // HW_DECIMATION       # 288 kS/s
CHANNEL_DECIMATION = 6
AUDIO_RATE = IQ_RATE // CHANNEL_DECIMATION      # 48 kHz

# Audio passbands per mode (Hz). "narrow" is used when the satellite asks for the
# narrow filter (FR-04). FM values are the one-sided channel width before the
# discriminator; the rest are the audio passband edges.
FM_CHANNEL_HZ = {"FM": (8000, 6000), "FM-N": (5500, 4500), "DATA-FM": (8000, 6000),
                 "LRPT": (15000, 15000)}
FM_AUDIO_HZ = {"FM": 5000, "FM-N": 5000, "DATA-FM": 8000, "LRPT": 8000}
FM_DEVIATION_HZ = {"FM": 5000, "FM-N": 2500, "DATA-FM": 3500, "LRPT": 20000}
# Meteor LRPT (QPSK 72 ksym/s) is decoded from the wideband IQ recording; the audio
# is only a monitor (FM discriminator of the centre of the signal).
LRPT_HALF_BW_HZ = 60_000
FLAT_FM = ("DATA-FM", "LRPT")
AM_CHANNEL_HZ = {"AM": (5000, 3000), "AM-N": (3000, 2200)}
SSB_PASSBAND_HZ = {"normal": (300, 2700), "narrow": (300, 2100)}
DATA_PASSBAND_HZ = {"normal": (200, 2900), "narrow": (300, 2400)}
CW_HALF_BW_HZ = {"normal": 250, "narrow": 120}


def lowpass_taps(cutoff_hz: float, fs: float, transition_hz: float) -> np.ndarray:
    """Windowed-sinc low-pass (Blackman), unity DC gain. Cutoff is the -6 dB point."""
    n = int(math.ceil(5.5 * fs / transition_hz)) | 1     # odd length, Blackman ~ 74 dB
    m = np.arange(n) - (n - 1) / 2
    h = np.sinc(2 * cutoff_hz / fs * m) * np.blackman(n)
    return (h / h.sum()).astype(np.float64)


def bandpass_complex_taps(lo_hz: float, hi_hz: float, fs: float, transition_hz: float) -> np.ndarray:
    """Complex band-pass for [lo, hi] (may be negative frequencies): a shifted low-pass."""
    lp = lowpass_taps((hi_hz - lo_hz) / 2, fs, transition_hz)
    n = np.arange(len(lp)) - (len(lp) - 1) / 2
    return lp * np.exp(2j * np.pi * (lo_hz + hi_hz) / 2 / fs * n)


class StreamFir:
    """FIR filter with optional decimation, continuous across blocks (overlap-save)."""

    def __init__(self, taps: np.ndarray, decim: int = 1):
        self.taps = np.asarray(taps)
        self.decim = decim
        self._hist: np.ndarray | None = None
        self._phase = 0
        self._spec: dict[tuple[int, bool], np.ndarray] = {}

    def reset(self) -> None:
        self._hist = None
        self._phase = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        m = len(self.taps)
        if self._hist is None:
            self._hist = np.zeros(m - 1, dtype=np.result_type(x.dtype, self.taps.dtype))
        buf = np.concatenate([self._hist, x])
        self._hist = buf[len(buf) - (m - 1):] if m > 1 else buf[:0]
        if len(x) == 0:
            return x[:0]
        nfft = 1 << (len(buf) - 1).bit_length()
        real = not np.iscomplexobj(buf) and not np.iscomplexobj(self.taps)
        key = (nfft, real)
        if key not in self._spec:
            self._spec[key] = (np.fft.rfft(self.taps, nfft) if real else np.fft.fft(self.taps, nfft))
        if real:
            y = np.fft.irfft(np.fft.rfft(buf, nfft) * self._spec[key], nfft)
        else:
            y = np.fft.ifft(np.fft.fft(buf, nfft) * self._spec[key])
        y = y[m - 1:len(buf)]                     # the outputs not touched by wrap-around
        if self.decim > 1:
            start = self._phase
            y = y[start::self.decim]
            self._phase = (start - len(x)) % self.decim
        return y


class Nco:
    """Phase-continuous complex mixer: shifts the signal by -freq_hz."""

    def __init__(self, fs: float):
        self.fs = fs
        self.freq_hz = 0.0
        self._phase = 0.0

    def mix(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        step = -2 * np.pi * self.freq_hz / self.fs
        ph = self._phase + step * np.arange(n)
        self._phase = float((self._phase + step * n) % (2 * np.pi))
        return x * np.exp(1j * ph).astype(np.complex64)


class Agc:
    """Audio AGC for AM/SSB/CW: fast attack, slow decay, per 5 ms chunk."""

    def __init__(self, fs: float, target: float = 0.3, decay_s: float = 0.6, hang_s: float = 0.3,
                 max_gain: float = 1e5):
        self.chunk = max(1, int(fs * 0.005))
        self.target = target
        self.decay = math.exp(-self.chunk / (fs * decay_s))
        self.hang = int(hang_s * fs / self.chunk)
        self.max_gain = max_gain
        self._env = 0.0
        self._hold = 0
        self._gain = 1.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        n_chunks = math.ceil(len(x) / self.chunk)
        gains = np.empty(n_chunks + 1)
        gains[0] = self._gain
        for i in range(n_chunks):
            peak = float(np.max(np.abs(x[i * self.chunk:(i + 1) * self.chunk])))
            if peak > self._env:
                self._env, self._hold = peak, self.hang
            elif self._hold > 0:
                self._hold -= 1
            else:
                self._env = max(peak, self._env * self.decay)
            self._gain = min(self.max_gain, self.target / max(self._env, 1e-12))
            gains[i + 1] = self._gain
        # linear gain ramp inside each chunk: no clicks at chunk borders
        pos = np.arange(len(x)) / self.chunk
        g = np.interp(pos, np.arange(n_chunks + 1), gains)
        return x * g


def deemphasis_taps(tau_us: float, fs: float) -> np.ndarray:
    """One-pole de-emphasis as a truncated FIR (impulse response down to -60 dB)."""
    a = 1 - math.exp(-1 / (tau_us * 1e-6 * fs))
    n = int(math.ceil(math.log(1e-3) / math.log(1 - a)))
    return a * (1 - a) ** np.arange(n)


def mode_kind(mode: str) -> str:
    m = mode.upper()
    if m in FM_CHANNEL_HZ:
        return "fm"
    if m in AM_CHANNEL_HZ:
        return "am"
    if m.startswith("CW"):
        return "cw"
    return "ssb"


class Demodulator:
    """48 kS/s complex baseband (carrier / dial frequency at 0 Hz) -> 48 kHz audio in [-1, 1]."""

    def __init__(self, mode: str, narrow: bool = False, cw_pitch_hz: int = 700,
                 fm_deemphasis_us: float = 530.0, fs: float = AUDIO_RATE):
        self.mode = mode.upper()
        self.narrow = narrow
        self.fs = fs
        self.kind = mode_kind(self.mode)
        w = 1 if narrow else 0
        self.agc: Agc | None = None
        self.audio_fir: StreamFir | None = None
        self.deemph: StreamFir | None = None
        self.shift: Nco | None = None
        if self.kind == "fm":
            ch = FM_CHANNEL_HZ[self.mode][w]
            self.chan = StreamFir(lowpass_taps(ch, fs, 3000))
            self.passband = (-ch, ch)
            self.scale = 1.0 / (2 * np.pi * FM_DEVIATION_HZ[self.mode] / fs)
            self.audio_fir = StreamFir(lowpass_taps(FM_AUDIO_HZ[self.mode], fs, 1500))
            if fm_deemphasis_us and self.mode not in FLAT_FM:
                self.deemph = StreamFir(deemphasis_taps(fm_deemphasis_us, fs))
                # keep a 1 kHz tone at the same level as without de-emphasis
                t = fm_deemphasis_us * 1e-6
                self.scale *= math.sqrt(1 + (2 * np.pi * 1000 * t) ** 2)
            self._prev = np.complex64(0)
            self.out_gain = 0.5
            if self.mode == "LRPT":
                self.passband = (-LRPT_HALF_BW_HZ, LRPT_HALF_BW_HZ)     # for the SNR meter
        elif self.kind == "am":
            ch = AM_CHANNEL_HZ[self.mode][w]
            self.chan = StreamFir(lowpass_taps(ch, fs, 800))
            self.passband = (-ch, ch)
            self._mean = None
        else:
            if self.kind == "cw":
                half = CW_HALF_BW_HZ["narrow" if narrow else "normal"]
                sign = -1 if self.mode == "CW-L" else 1
                # The dial frequency is the carrier; the tone is heard at the pitch.
                self.shift = Nco(fs)
                self.shift.freq_hz = -sign * cw_pitch_hz
                lo, hi = sorted((sign * (cw_pitch_hz - half), sign * (cw_pitch_hz + half)))
                self.passband = (-half, half)          # around the carrier, for the meter
                taps = bandpass_complex_taps(lo, hi, fs, 150)
            else:
                table = DATA_PASSBAND_HZ if self.mode.startswith("DATA") else SSB_PASSBAND_HZ
                lo, hi = table["narrow" if narrow else "normal"]
                if self.mode.endswith("LSB"):
                    lo, hi = -hi, -lo
                self.passband = (lo, hi)
                taps = bandpass_complex_taps(lo, hi, fs, 250)
            self.chan = StreamFir(taps)
            self.agc = Agc(fs)

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "fm":
            y = self.chan.process(x)
            prev = np.concatenate([[self._prev], y[:-1]]) if len(y) else y
            if len(y):
                self._prev = y[-1]
            a = np.angle(y * np.conj(prev)) * self.scale
            if self.deemph is not None:
                a = self.deemph.process(a)
            a = self.audio_fir.process(a)
            return np.clip(a * self.out_gain, -1, 1)
        if self.kind == "am":
            env = np.abs(self.chan.process(x))
            if len(env) == 0:
                return env
            m = float(env.mean())
            self._mean = m if self._mean is None else 0.95 * self._mean + 0.05 * m
            return np.clip((env - self._mean) / max(self._mean, 1e-12) * 0.5, -1, 1)
        if self.shift is not None:
            x = self.shift.mix(x)
        y = self.chan.process(x).real
        return np.clip(self.agc.process(y), -1, 1)


def to_int16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def power_db(x: float) -> float:
    return 10 * math.log10(max(x, 1e-20))


class ChannelMeter:
    """Signal level and SNR of the channel from the 288 kS/s spectrum.

    The noise reference is the median power density over the whole IF band (the
    satellite occupies only a few percent of it), so the SNR does not depend on
    the gain setting or the AGC.
    """

    NFFT = 8192

    def __init__(self, fs: float = IQ_RATE, usable_hz: float = 90_000, dc_guard_hz: float = 3000):
        self.fs = fs
        self.freqs = np.fft.fftshift(np.fft.fftfreq(self.NFFT, 1 / fs))
        self.win = np.hanning(self.NFFT).astype(np.float32)
        self.wpow = float(np.sum(self.win ** 2))
        self.usable_hz = usable_hz
        self.dc_guard_hz = dc_guard_hz

    def measure(self, iq: np.ndarray, center_hz: float, passband: tuple[float, float]) -> dict | None:
        """Level of [center+lo, center+hi] in `iq` (frequencies relative to the LO)."""
        if len(iq) < self.NFFT:
            return None
        seg = iq[-self.NFFT:]
        psd = np.abs(np.fft.fftshift(np.fft.fft(seg * self.win))) ** 2 / (self.wpow * self.fs)
        f = self.freqs
        lo, hi = center_hz + passband[0], center_hz + passband[1]
        in_ch = (f >= lo) & (f <= hi)
        ref = (np.abs(f) <= self.usable_hz) & (np.abs(f) >= self.dc_guard_hz) & \
              ((f < lo - 2000) | (f > hi + 2000))
        if not in_ch.any() or not ref.any():
            return None
        df = self.fs / self.NFFT
        bw = hi - lo
        ch_pow = float(psd[in_ch].sum() * df)
        noise_density = float(np.median(psd[ref]))
        snr = power_db(ch_pow / (noise_density * bw)) if noise_density > 0 else 0.0
        return {"level_dbfs": round(power_db(ch_pow), 1),
                "noise_dbfs_hz": round(power_db(noise_density), 1),
                "snr_db": round(max(snr, 0.0), 1)}
