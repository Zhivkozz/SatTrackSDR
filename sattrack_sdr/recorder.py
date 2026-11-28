"""Recording of the SDR receiver's demodulated audio to WAV (FR-40, FR-41).

The `wave` module rewrites the header after every block, so after a crash the
file is nearly valid; `repair_wav()` fixes the sizes completely (FR-34).
"""

from __future__ import annotations

import logging
import queue
import struct
import threading
import wave
from pathlib import Path

log = logging.getLogger(__name__)


class RecorderError(RuntimeError):
    pass


class _WavWriter:
    """Queue + writer thread, so the DSP thread never waits for the disk."""

    def __init__(self, path: Path, channels: int, samplerate: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._q: queue.Queue = queue.Queue()
        self._wav = wave.open(str(path), "wb")
        self._wav.setnchannels(channels)
        self._wav.setsampwidth(2)
        self._wav.setframerate(samplerate)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def put(self, pcm: bytes) -> None:
        self._q.put(pcm)

    def _run(self) -> None:
        while True:
            chunk = self._q.get()
            if chunk is None:
                break
            try:
                self._wav.writeframes(chunk)
            except Exception as e:  # disk full etc.
                log.error("Грешка при запис на %s: %s", self.path.name, e)

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10)
        self._wav.close()


class SdrRecorder:
    """Writes the receiver's demodulated audio (48 kHz mono) to WAV (FR-40).

    With save_iq the Doppler-corrected baseband is also kept next to it as
    `<name>_iq.wav` (48 kS/s, stereo I/Q) for later decoding in other programs.
    In LRPT mode the IQ file is always written, with the full 288 kS/s band:
    the pictures are decoded from it.
    """

    used_path = "sdr"

    def __init__(self, radio, save_iq: bool = False):
        self.radio = radio
        self.save_iq = save_iq
        self.path: Path | None = None
        self.iq_path: Path | None = None
        self._audio: _WavWriter | None = None
        self._iq: _WavWriter | None = None

    def start(self, path: Path) -> None:
        from sattrack_sdr.dsp import AUDIO_RATE
        self.path = path
        self._audio = _WavWriter(path, 1, AUDIO_RATE)
        self.radio.add_audio_sink(self._audio.put)
        self.iq_path = None
        wide = getattr(self.radio, "wideband_iq", False)
        if (self.save_iq or wide) and hasattr(self.radio, "add_iq_sink"):
            rate = getattr(self.radio, "iq_rate", AUDIO_RATE)
            self.iq_path = path.with_name(path.stem + "_iq.wav")
            self._iq = _WavWriter(self.iq_path, 2, rate)
            self.radio.add_iq_sink(self._iq.put)
            log.info("IQ запис (%d S/s): %s", rate, self.iq_path.name)
        log.info("Запис (SDR, %d Hz): %s", AUDIO_RATE, path)

    def stop(self) -> None:
        if self._audio is not None:
            self.radio.remove_audio_sink(self._audio.put)
            self._audio.close()
            self._audio = None
        if self._iq is not None:
            self.radio.remove_iq_sink(self._iq.put)
            self._iq.close()
            self._iq = None


class NullRecorder:
    """За dry-run: не записва нищо."""
    path: Path | None = None

    def start(self, path: Path) -> None:
        self.path = None
        log.info("[dry-run] без аудио запис (би бил %s)", path)

    def stop(self) -> None:
        pass


def repair_wav(path: Path) -> bool:
    """Поправя RIFF и data размерите по действителния размер на файла."""
    try:
        with open(path, "r+b") as f:
            head = f.read(4096)
            if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return False
            pos = 12
            while pos + 8 <= len(head):
                cid, size = head[pos:pos + 4], struct.unpack("<I", head[pos + 4:pos + 8])[0]
                if cid == b"data":
                    f.seek(0, 2)
                    total = f.tell()
                    data_len = total - (pos + 8)
                    data_len -= data_len % 2
                    f.seek(4)
                    f.write(struct.pack("<I", pos + data_len))
                    f.seek(pos + 4)
                    f.write(struct.pack("<I", data_len))
                    return True
                pos += 8 + size + (size & 1)
    except OSError as e:
        log.warning("Не може да се поправи %s: %s", path, e)
    return False
