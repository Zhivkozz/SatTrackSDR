"""Scheduler with a fake clock, the dry-run receiver and no network."""

import json
from datetime import datetime, timedelta, timezone

from conftest import ISS_TLE
from sattrack_sdr.controls import Controls
from sattrack_sdr.passlog import PassLog
from sattrack_sdr.radio.base import RadioError
from sattrack_sdr.radio.dryrun import DryRunRadio
from sattrack_sdr.recorder import NullRecorder
from sattrack_sdr.scheduler import Scheduler
from sattrack_sdr.sources import DataStore, RefreshReport


class FakeClock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += timedelta(seconds=max(s, 0.5))


class OfflineStore(DataStore):
    def refresh(self, candidates_norad=None):
        return RefreshReport(ok={"tle": False}, errors={"tle": "offline"})


def make(cfg, t0, radio=None):
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    (cfg.cache_dir / "amateur.tle").write_text(ISS_TLE, encoding="utf-8")
    (cfg.cache_dir / "transmitters.json").write_text("[]", encoding="utf-8")
    clock = FakeClock(t0)
    store = OfflineStore(cfg, now=clock.now)
    controls = Controls(cfg.data_dir / "PAUSE", keyboard=False)
    radio = radio or DryRunRadio(echo=False)
    return Scheduler(cfg, store, radio, NullRecorder(), PassLog(cfg), controls, clock, dry_run=True), radio


T0 = datetime(2014, 1, 21, 0, 0, tzinfo=timezone.utc)


def freqs_sent(radio):
    return [c[1] for c in radio.calls if c[0] == "freq"]


def test_full_pass_dry_run(cfg):
    cfg.raw["passes"]["min_elevation_deg"] = 10
    sch, radio = make(cfg, T0)
    sch.run(max_passes=1)
    freqs = freqs_sent(radio)
    names = [c[0] for c in radio.calls]
    # tuned and set to FM before the device is taken, released at the end
    assert names.index("freq") < names.index("open") and names.index("mode") < names.index("open")
    assert ("mode", "FM") in radio.calls
    assert radio.calls[-1] == ("close",)
    assert len(freqs) >= 3
    assert freqs[0] > 145_800_000 > freqs[-1]          # Doppler falls monotonically
    assert all(a >= b for a, b in zip(freqs, freqs[1:]))
    assert all(abs(a - b) >= 50 for a, b in zip(freqs[1:], freqs[2:]))
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in (cfg.data_dir / "passes").glob("*.json")]
    assert len(recs) == 1 and recs[0]["status"] == "complete"
    assert recs[0]["snr_db"]["samples"] > 0
    assert (cfg.data_dir / "index.json").exists()


def test_start_during_pass_records_immediately(cfg):
    """Started while the satellite is up: recording begins at once."""
    from sattrack_sdr.catalog import SatEntry
    from sattrack_sdr.predict import Predictor
    cfg.raw["passes"]["min_elevation_deg"] = 10
    first = Predictor(cfg.station, ISS_TLE).passes(
        [SatEntry(25544, "ISS", 145_800_000, "FM")], T0, 24, 10)[0]
    mid = first.aos + timedelta(minutes=3)
    sch, radio = make(cfg, mid)
    sch.run(max_passes=1)
    rec = json.loads(next((cfg.data_dir / "passes").glob("*.json")).read_text(encoding="utf-8"))
    assert rec["status"] == "complete"
    assert 175 <= rec["late_start_s"] <= 185
    assert "закъснение" in rec["events"][0]
    assert radio.calls.count(("open",)) == 1


def test_configure_sets_narrow_and_pitch(cfg):
    from sattrack_sdr.catalog import SatEntry
    sch, radio = make(cfg, T0)
    sch._configure_radio(SatEntry(25544, "X", 145_800_000, "CW", filter="narrow", cw_pitch_hz=600), 145_803_357)
    assert radio.get_freq() == 145_803_357
    assert radio.get_mode() == "CW"
    assert ("narrow", True) in radio.calls and ("cw_pitch", 600) in radio.calls


def test_pause_aborts_and_releases(cfg):
    cfg.raw["passes"]["min_elevation_deg"] = 10
    sch, radio = make(cfg, T0)
    sch.startup()
    p = sch.schedule[0]
    sch.clock.t = p.aos
    (cfg.data_dir / "PAUSE").write_text("x")
    sch.run_pass(p)  # pause is on -> stops at once
    rec = json.loads(next((cfg.data_dir / "passes").glob("*.json")).read_text(encoding="utf-8"))
    assert rec["status"] == "aborted"
    assert radio.calls[-1] == ("close",)  # the device is released after a pause too


class DeadRadio(DryRunRadio):
    def open(self):
        raise RadioError("няма приемник")


def test_dead_radio_skips_pass(cfg):
    cfg.raw["passes"]["min_elevation_deg"] = 10
    sch, _ = make(cfg, T0, radio=DeadRadio(echo=False))
    sch.run(max_passes=1)  # must not raise
    assert not list((cfg.data_dir / "passes").glob("*.json"))
