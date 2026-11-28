"""SDR receiver: IQ source + software tuning, Doppler correction and demodulation.

The hardware LO stays put during a pass: it is parked `lo_offset_hz` above the
satellite (away from the zero-IF DC spike), and the Doppler shift is followed by
a phase-continuous NCO, so frequency updates are free and glitch-free.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from sattrack_sdr import dsp
from sattrack_sdr.radio.base import Radio, RadioError

log = logging.getLogger(__name__)

RETUNE_HZ = 25_000        # move the hardware LO only if the channel drifts this far
BLOCK_S = 0.02            # DSP block length
METER_INTERVAL_S = 0.5


class SdrReceiver(Radio):
    def __init__(self, source, lo_offset_hz: int = 50_000, fm_deemphasis_us: float = 530.0):
        super().__init__()
        self.source = source
        self.lo_offset_hz = lo_offset_hz
        self.fm_deemphasis_us = fm_deemphasis_us
        self.freq = 145_800_000
        self.mode = "FM"
        self.narrow = False
        self.cw_pitch = 700
        self.lo_hz = float(self.freq + lo_offset_hz)
        self.dropped = 0
        self.wideband_iq = False         # LRPT: the IQ sinks get the full 288 kS/s band
        self._iq_sinks: list = []
        self._lock = threading.Lock()
        self._q: queue.Queue = queue.Queue(maxsize=400)
        self._worker: threading.Thread | None = None
        self._running = False
        self._level: dict | None = None
        self._next_meter = 0.0
        self.meter = dsp.ChannelMeter()
        self._reset_chain()

    # --- chain ---
    def _reset_chain(self) -> None:
        self.nco = dsp.Nco(dsp.IQ_RATE)
        self.stage1 = dsp.StreamFir(dsp.lowpass_taps(16_000, dsp.IQ_RATE, 8_000), dsp.CHANNEL_DECIMATION)
        self._tail = np.zeros(0, np.complex64)    # recent raw IQ for the meter
        self._make_demod()
        self._update_nco()

    def _make_demod(self) -> None:
        self.demod = dsp.Demodulator(self.mode, self.narrow, self.cw_pitch, self.fm_deemphasis_us)

    def _update_nco(self) -> None:
        self.nco.freq_hz = self.freq - self.lo_hz

    def _offset(self) -> int:
        """LO offset from the satellite. A wideband LRPT signal (+-60 kHz) does not fit
        beside the DC spike in the 200 kHz IF band, so the LO sits on it (the API
        removes the DC offset)."""
        return 0 if self.wideband_iq else self.lo_offset_hz

    @property
    def iq_rate(self) -> int:
        return dsp.IQ_RATE if self.wideband_iq else dsp.AUDIO_RATE

    def process_iq(self, iq: np.ndarray) -> np.ndarray:
        """One block of raw IQ (at dsp.IQ_RATE) -> audio in [-1, 1]. Also feeds the sinks."""
        with self._lock:
            n = dsp.ChannelMeter.NFFT
            self._tail = np.concatenate([self._tail, iq])[-n:]
            mixed = self.nco.mix(iq)
            base = self.stage1.process(mixed)
            audio = self.demod.process(base)
            now = time.monotonic()
            if now >= self._next_meter and len(self._tail) >= n:
                self._next_meter = now + METER_INTERVAL_S
                lvl = self.meter.measure(self._tail, self.freq - self.lo_hz, self.demod.passband)
                if lvl is not None:
                    self._level = lvl
        if self._sinks:
            self._emit_audio(dsp.to_int16(audio))
        iq_out = mixed if self.wideband_iq else base
        if self._iq_sinks and len(iq_out):
            st = np.empty(2 * len(iq_out), np.float32)
            st[0::2], st[1::2] = iq_out.real, iq_out.imag
            pcm = dsp.to_int16(st * 4)       # the AGC keeps the IQ well below full scale
            for fn in list(self._iq_sinks):
                fn(pcm)
        return audio

    # --- Radio interface ---
    def identify(self) -> str:
        if self._running:
            return getattr(self.source, "description", "") or self.source.probe()
        return self.source.probe()

    def open(self) -> None:
        if self._running:
            return
        self.lo_hz = float(self.freq + self._offset())
        with self._lock:
            self._reset_chain()
        self._q = queue.Queue(maxsize=400)
        self.source.error = None
        self.source.start(self.lo_hz, self._on_iq)
        self._running = True
        self._worker = threading.Thread(target=self._work, name="sdr-dsp", daemon=True)
        self._worker.start()

    def close(self) -> None:
        if not self._running:
            return
        self._running = False
        try:
            self.source.stop()
        finally:
            # The source has stopped: make room for the stop marker so put() cannot block.
            try:
                while True:
                    self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put(None)
            if self._worker:
                self._worker.join(timeout=5)
            self._worker = None
            if self.dropped:
                log.warning("SDR: %d блока IQ са изпуснати (бавен компютър?)", self.dropped)
                self.dropped = 0

    def _on_iq(self, iq: np.ndarray) -> None:
        try:
            self._q.put_nowait(iq)
        except queue.Full:
            self.dropped += 1

    def _work(self) -> None:
        want = int(dsp.IQ_RATE * BLOCK_S)
        done = False
        while not done:
            item = self._q.get()
            if item is None:
                return
            parts, n = [item], len(item)
            while n < want:
                try:
                    nxt = self._q.get(timeout=BLOCK_S)
                except queue.Empty:
                    break
                if nxt is None:          # stop after this last block
                    done = True
                    break
                parts.append(nxt)
                n += len(nxt)
            try:
                self.process_iq(np.concatenate(parts))
            except Exception:
                log.exception("SDR: грешка в обработката на сигнала")

    def get_freq(self) -> int:
        return int(self.freq)

    def set_freq(self, hz: int) -> None:
        hz = int(round(hz))
        if not 1_000_000 <= hz <= 2_000_000_000:
            raise ValueError(f"Честота {hz} Hz е извън обхвата на RSP1B")
        with self._lock:
            self.freq = hz
            if abs((hz - self.lo_hz) + self._offset()) > RETUNE_HZ:
                new_lo = float(hz + self._offset())
                if self._running:
                    self.source.retune(new_lo)
                    log.info("SDR: LO преместен на %.3f MHz", new_lo / 1e6)
                self.lo_hz = new_lo
            self._update_nco()

    def get_mode(self) -> str:
        return self.mode

    def set_mode(self, mode: str) -> None:
        from sattrack_sdr.config import MODES
        if mode.upper() not in MODES:
            raise ValueError(f"Непознат режим {mode!r}")
        with self._lock:
            self.mode = mode.upper()
            self.wideband_iq = self.mode == "LRPT"
            self._make_demod()

    def set_narrow(self, narrow: bool) -> None:
        with self._lock:
            self.narrow = bool(narrow)
            self._make_demod()

    def set_cw_pitch(self, hz: int) -> None:
        if not 300 <= hz <= 1200:
            raise ValueError("CW тонът трябва да е между 300 и 1200 Hz")
        with self._lock:
            self.cw_pitch = int(hz)
            self._make_demod()

    def _check(self) -> None:
        if self.source.error:
            raise RadioError(f"SDR: {self.source.error}")

    def read_smeter(self) -> float:
        self._check()
        return self._level["snr_db"] if self._level else 0.0

    def read_level(self) -> dict | None:
        self._check()
        if self._level is None:
            return None
        return {**self._level, "overloads": getattr(self.source, "overloads", 0),
                "gain_db": getattr(self.source, "gain_db", None)}

    # --- raw baseband for the optional IQ recording (48 kS/s, stereo int16 I/Q) ---
    def add_iq_sink(self, fn) -> None:
        self._iq_sinks.append(fn)

    def remove_iq_sink(self, fn) -> None:
        if fn in self._iq_sinks:
            self._iq_sinks.remove(fn)


class SimSource:
    """Synthetic IQ for tests and `sdr-test --sim`: noise plus an optional FM carrier
    with a 1 kHz tone at `signal_hz`."""

    sample_rate = dsp.IQ_RATE

    def __init__(self, signal_hz: float | None = None, snr_db: float = 20.0, tone_hz: float = 1000.0,
                 deviation_hz: float = 3000.0, realtime: bool = True, seed: int = 1):
        self.signal_hz = signal_hz
        self.snr_db = snr_db
        self.tone_hz = tone_hz
        self.deviation_hz = deviation_hz
        self.realtime = realtime
        self.error: str | None = None
        self.overloads = 0
        self.description = "симулиран приемник"
        self.lo_hz = 0.0
        self._rng = np.random.default_rng(seed)
        self._n = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def probe(self) -> str:
        return self.description

    def block(self, n: int) -> np.ndarray:
        """Next n samples (also used directly by tests)."""
        noise_amp = 0.01
        x = (self._rng.normal(size=n) + 1j * self._rng.normal(size=n)) * noise_amp / np.sqrt(2)
        if self.signal_hz is not None:
            t = (self._n + np.arange(n)) / self.sample_rate
            # SNR measured in a 16 kHz channel against the noise density of the band
            amp = noise_amp * np.sqrt(16_000 / self.sample_rate * 10 ** (self.snr_db / 10))
            off = self.signal_hz - self.lo_hz
            phase = 2 * np.pi * off * t + self.deviation_hz / self.tone_hz * np.sin(2 * np.pi * self.tone_hz * t)
            x = x + amp * np.exp(1j * phase)
        self._n += n
        return x.astype(np.complex64)

    def start(self, center_hz: float, on_iq) -> None:
        self.lo_hz = center_hz
        self._stop.clear()

        def run():
            n = self.sample_rate // 100
            t0 = time.monotonic()
            k = 0
            while not self._stop.is_set():
                on_iq(self.block(n))
                k += 1
                if self.realtime:
                    time.sleep(max(0.0, t0 + k * 0.01 - time.monotonic()))

        self._thread = threading.Thread(target=run, name="sim-iq", daemon=True)
        self._thread.start()

    def retune(self, center_hz: float) -> None:
        self.lo_hz = center_hz

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
