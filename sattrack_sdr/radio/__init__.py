"""Receiver layer (SDRplay RSP1B) — receive only."""

from sattrack_sdr.radio.base import Radio, RadioError


def make_radio(cfg, dry_run: bool, sim: bool = False) -> Radio:
    """dry_run: no device and no DSP. sim: the full DSP chain on synthetic IQ."""
    if dry_run:
        from sattrack_sdr.radio.dryrun import DryRunRadio
        return DryRunRadio()
    from sattrack_sdr.radio.sdr import SdrReceiver, SimSource
    s = cfg.section("sdr")
    if sim:
        source = SimSource(signal_hz=145_800_000)
    else:
        from sattrack_sdr.radio.sdrplay import SdrplaySource
        source = SdrplaySource(s)
    return SdrReceiver(source, s["lo_offset_hz"], s["fm_deemphasis_us"])


__all__ = ["Radio", "RadioError", "make_radio"]
