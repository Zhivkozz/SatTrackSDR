"""Short reception test: tune, record a few seconds and report the levels.

Shared by `sattrack-sdr sdr-test --listen` and the GUI button.
"""

from __future__ import annotations

import math
import time
import wave
from pathlib import Path

import numpy as np

from sattrack_sdr.recorder import SdrRecorder


def listen(radio, path: Path, freq_hz: int, mode: str, seconds: float = 5.0) -> dict:
    """Records `seconds` of demodulated audio to `path`. The radio is opened and closed here."""
    radio.set_freq(freq_hz)
    radio.set_mode(mode)
    radio.set_narrow(False)
    radio.open()
    snr: list[float] = []
    levels: list[dict] = []
    rec = SdrRecorder(radio)
    try:
        time.sleep(0.5)                     # settle: AGC, DC offset correction
        rec.start(path)
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            time.sleep(0.5)
            snr.append(radio.read_smeter())
            lvl = radio.read_level()
            if lvl:
                levels.append(lvl)
    finally:
        rec.stop()
        radio.close()
    with wave.open(str(path)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float)
    rms = math.sqrt(float(np.mean(a ** 2))) if len(a) else 0.0
    peak = float(np.abs(a).max()) if len(a) else 0.0
    last = levels[-1] if levels else {}
    return {
        "file": path,
        "seconds": len(a) / 48000,
        "snr_db": max(snr) if snr else None,
        "level_dbfs": last.get("level_dbfs"),
        "noise_dbfs_hz": last.get("noise_dbfs_hz"),
        "overloads": last.get("overloads", 0),
        "gain_db": last.get("gain_db"),
        "audio_peak_dbfs": 20 * math.log10(max(peak, 1) / 32767),
        "audio_rms_dbfs": 20 * math.log10(max(rms, 1) / 32767),
    }


def format_result(r: dict) -> str:
    lines = [f"Записани {r['seconds']:.1f} s: {r['file']}",
             f"SNR в канала: {r['snr_db']:.1f} dB" if r["snr_db"] is not None else "SNR: —",
             f"Ниво в канала: {r['level_dbfs']} dBFS, шум {r['noise_dbfs_hz']} dBFS/Hz"
             if r["level_dbfs"] is not None else "Ниво: —",
             f"Аудио: пик {r['audio_peak_dbfs']:.1f} dBFS, средно {r['audio_rms_dbfs']:.1f} dBFS"]
    if r.get("gain_db") is not None:
        lines.append(f"Усилване на RSP: {r['gain_db']:.1f} dB")
    if r["overloads"]:
        lines.append(f"ВНИМАНИЕ: {r['overloads']} претоварвания на входа — увеличете sdr.lna_state "
                     "или включете rf_notch.")
    if r["seconds"] < 1:
        lines.append("ВНИМАНИЕ: почти няма аудио — приемникът не подава данни.")
    return "\n".join(lines)
