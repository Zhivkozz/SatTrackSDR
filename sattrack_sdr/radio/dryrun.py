"""Receiver without hardware (FR-25): settings are only logged, levels are simulated."""

from __future__ import annotations

import logging
import random

from sattrack_sdr.config import MODES
from sattrack_sdr.radio.base import Radio

log = logging.getLogger(__name__)


class DryRunRadio(Radio):
    def __init__(self, echo: bool = True):
        super().__init__()
        self.echo = echo
        self.calls: list[tuple] = []      # every operation, for tests
        self.freq = 145_000_000
        self.mode = "FM"
        self.is_open = False

    def _log(self, *call) -> None:
        self.calls.append(call)
        if self.echo:
            log.info("[dry-run] SDR %s", " ".join(str(c) for c in call))

    def identify(self) -> str:
        return "dry-run (без приемник)"

    def open(self) -> None:
        self.is_open = True
        self._log("open")

    def close(self) -> None:
        if self.is_open:
            self.is_open = False
            self._log("close")

    def get_freq(self) -> int:
        return self.freq

    def set_freq(self, hz: int) -> None:
        self.freq = int(round(hz))
        self._log("freq", self.freq)

    def get_mode(self) -> str:
        return self.mode

    def set_mode(self, mode: str) -> None:
        if mode.upper() not in MODES:
            raise ValueError(f"Непознат режим {mode!r}")
        self.mode = mode.upper()
        self._log("mode", self.mode)

    def set_narrow(self, narrow: bool) -> None:
        self._log("narrow", bool(narrow))

    def set_cw_pitch(self, hz: int) -> None:
        self._log("cw_pitch", hz)

    def read_smeter(self) -> float:
        return round(random.uniform(0, 25), 1)
