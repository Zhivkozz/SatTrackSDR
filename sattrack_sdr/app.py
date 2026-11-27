"""Assembles the scheduler — shared by the command line and the GUI."""

from __future__ import annotations

from sattrack_sdr.controls import Controls
from sattrack_sdr.passlog import PassLog
from sattrack_sdr.radio import make_radio
from sattrack_sdr.recorder import NullRecorder, SdrRecorder
from sattrack_sdr.scheduler import Scheduler
from sattrack_sdr.sources import DataStore


def build_scheduler(cfg, dry_run: bool = False, clock=None, only_norad: int | None = None,
                    keyboard: bool = True) -> Scheduler:
    """dry-run: no receiver and no audio; pass records go to cache/dryrun (outside Git)."""
    radio = make_radio(cfg, dry_run)
    recorder = NullRecorder() if dry_run else SdrRecorder(radio, cfg.section("recording")["save_iq"])
    passlog = PassLog(cfg, cfg.cache_dir / "dryrun") if dry_run else PassLog(cfg)
    controls = Controls(cfg.data_dir / "PAUSE", keyboard=keyboard)
    return Scheduler(cfg, DataStore(cfg), radio, recorder, passlog,
                     controls, clock, dry_run=dry_run, only_norad=only_norad)
