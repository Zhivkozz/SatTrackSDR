"""Common receiver interface. The RSP1B can only receive: there is no transmit path."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

AudioSink = Callable[[bytes], None]


class RadioError(RuntimeError):
    """The receiver is missing, busy or reported an error (FR-33)."""


class Radio(ABC):
    """High level: frequency, mode, filter, signal level and the demodulated audio."""

    def __init__(self) -> None:
        self._sinks: list[AudioSink] = []

    def open(self) -> None:  # pragma: no cover - nothing by default
        """Take the device and start streaming."""

    def close(self) -> None:  # pragma: no cover
        """Stop streaming and release the device for other programs."""

    @abstractmethod
    def identify(self) -> str:
        """Short description of the device (model, serial number). Raises RadioError."""

    @abstractmethod
    def get_freq(self) -> int: ...

    @abstractmethod
    def set_freq(self, hz: int) -> None: ...

    @abstractmethod
    def get_mode(self) -> str: ...

    @abstractmethod
    def set_mode(self, mode: str) -> None: ...

    @abstractmethod
    def set_narrow(self, narrow: bool) -> None: ...

    @abstractmethod
    def set_cw_pitch(self, hz: int) -> None: ...

    @abstractmethod
    def read_smeter(self) -> float:
        """Signal-to-noise ratio in the channel, dB."""

    def read_level(self) -> dict | None:
        """Last channel measurement: level_dbfs, noise_dbfs_hz, snr_db (None if unknown)."""
        return None

    # --- demodulated audio (16-bit mono PCM at dsp.AUDIO_RATE) ---
    def add_audio_sink(self, fn: AudioSink) -> None:
        self._sinks.append(fn)

    def remove_audio_sink(self, fn: AudioSink) -> None:
        if fn in self._sinks:
            self._sinks.remove(fn)

    def _emit_audio(self, pcm: bytes) -> None:
        for fn in list(self._sinks):
            fn(pcm)

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()
