"""Meteor LRPT decoder on a synthetic transmission built from the bottom up."""

import json
import wave

import numpy as np
import pytest

from sattrack_sdr import lrpt

RS = lrpt.ReedSolomon()


# ------------------------------------------------------------------ transmitter (test only)
def bit_writer():
    out = []

    def put(value, n):
        out.extend((value >> (n - 1 - i)) & 1 for i in range(n))
    return out, put


def _category(v):
    return 0 if v == 0 else int(abs(v)).bit_length()


def encode_blocks(blocks_zz):
    """Quantized zigzag coefficient lists -> Meteor/JPEG Huffman bytes (DC differential)."""
    dc = lrpt.huffman_codes(lrpt.DC_BITS, lrpt.DC_VALS)
    ac = lrpt.huffman_codes(lrpt.AC_BITS, lrpt.AC_VALS)
    bits, put = bit_writer()

    def value(v, size):
        put(v if v >= 0 else v + (1 << size) - 1, size)

    prev = 0
    for zz in blocks_zz:
        d = zz[0] - prev
        prev = zz[0]
        c = _category(d)
        put(*dc[c])
        if c:
            value(d, c)
        run = 0
        last = max([k for k in range(1, 64) if zz[k]] or [0])
        for k in range(1, last + 1):
            if zz[k] == 0:
                run += 1
                continue
            while run > 15:
                put(*ac[0xF0])
                run -= 16
            s = _category(zz[k])
            put(*ac[(run << 4) | s])
            value(zz[k], s)
            run = 0
        if last < 63:
            put(*ac[0x00])
    bits += [1] * (-len(bits) % 8)
    return np.packbits(np.array(bits, np.uint8)).tobytes()


Q = 80


def block_value(apid, row, blk):
    return 30 + 40 * (apid - 64) + 3 * row + blk % 14 * 4


def mcu_packet(apid, row, mcu):
    dq0 = lrpt.quant_table(Q)[0]
    blocks = []
    for b in range(14):
        zz = [0] * 64
        zz[0] = int(round(8 * (block_value(apid, row, mcu + b) - 128) / dq0))
        if b == 3:
            zz[1] = 2                                  # one AC coefficient exercises the AC path
        blocks.append(zz)
    head = bytes(8) + bytes([mcu, 0, 0, 0, 0, Q])
    return head + encode_blocks(blocks)


def ccsds_packet(apid, seq, payload):
    n = len(payload) - 1
    return bytes([0x08 | apid >> 8, apid & 0xFF, 0xC0 | (seq >> 8) & 0x3F, seq & 0xFF, n >> 8, n & 0xFF]) + payload


def packet_stream(rows, apids=(64, 65, 66), seq0=16300):
    out, seq = b"", seq0
    for r in range(rows):
        for a in apids:
            for m in range(0, 196, 14):
                out += ccsds_packet(a, seq % 16384, mcu_packet(a, r, m))
                seq += 1
        out += ccsds_packet(70, seq % 16384, bytes(40))
        seq += 1
    return out


def frames_from_stream(stream, starts):
    """M_PDU zones of 882 bytes with first header pointers -> 1024-byte CADUs."""
    zone = 882
    out = []
    starts = sorted(starts)
    for i, pos in enumerate(range(0, len(stream), zone)):
        z = stream[pos:pos + zone].ljust(zone, b"\x00")
        inside = [s - pos for s in starts if pos <= s < pos + zone]
        fhp = inside[0] if inside else 0x7FF
        data = bytes([0x40, 0x05]) + i.to_bytes(3, "big") + bytes(3) + bytes([fhp >> 8, fhp & 0xFF]) + z
        block = bytearray(1020)
        for k in range(4):
            cw = data[k::4]
            block[k::4] = cw + RS.encode(cw)
        out.append(lrpt.ASM.to_bytes(4, "big") + bytes(np.frombuffer(bytes(block), np.uint8) ^ lrpt.PN))
    return out


def packet_starts(stream):
    pos, out = 0, []
    while pos + 6 <= len(stream):
        out.append(pos)
        pos += 6 + ((stream[pos + 4] << 8) | stream[pos + 5]) + 1
    return out


def modulate(frames, esn0_db=9.0, offset_hz=1234.0, clock=1 + 3e-5, rotate_after=None, seed=5):
    bits = np.unpackbits(np.frombuffer(b"".join(frames), np.uint8))
    c = lrpt.conv_encode(bits).reshape(-1, 2).astype(int)
    sym = ((1 - 2 * c[:, 0]) + 1j * (1 - 2 * c[:, 1])) / np.sqrt(2)
    if rotate_after is not None:
        sym[rotate_after:] *= 1j                      # a 90 degree phase slip
    up = np.zeros(len(sym) * lrpt.SPS, complex)
    up[::lrpt.SPS] = sym
    x = np.convolve(up, lrpt.rrc_taps(), mode="same")
    # transmitter symbol clock slightly off: resample
    t = np.arange(0, len(x) - 2, clock)
    x = np.interp(t, np.arange(len(x)), x.real) + 1j * np.interp(t, np.arange(len(x)), x.imag)
    rng = np.random.default_rng(seed)
    lead = int(0.3 * lrpt.IQ_RATE)
    x = np.concatenate([np.zeros(lead), x, np.zeros(lead)])
    n = np.arange(len(x))
    x = x * np.exp(2j * np.pi * offset_hz * n / lrpt.IQ_RATE + 0.7j)
    sig_pow = np.mean(np.abs(x[lead:-lead]) ** 2)
    noise = np.sqrt(sig_pow * lrpt.SPS / 10 ** (esn0_db / 10) / 2)
    return 0.1 * (x + noise * (rng.normal(size=len(x)) + 1j * rng.normal(size=len(x))))


def save_iq(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(lrpt.IQ_RATE)
        st = np.empty(2 * len(x), np.float32)
        st[0::2], st[1::2] = x.real, x.imag
        w.writeframes((np.clip(st, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def make_recording(path, rows=8, **kw):
    stream = packet_stream(rows)
    frames = frames_from_stream(stream, packet_starts(stream))
    return save_iq(path, modulate(frames, **kw)), len(frames)


# ------------------------------------------------------------------ units
def test_tables():
    assert list(lrpt.PN[:8]) == [0xFF, 0x48, 0x0E, 0xC0, 0x9A, 0x0D, 0x70, 0xBC]
    assert sorted(lrpt.AC_VALS) == sorted([0x00, 0xF0] + [r << 4 | s for r in range(16) for s in range(1, 11)])
    assert list(lrpt.ZIGZAG[:10]) == [0, 1, 8, 16, 9, 2, 3, 10, 17, 24]
    assert list(RS.to_dual[:5]) == [0x00, 0x7B, 0xAF, 0xD4, 0x99]       # Karn's Taltab
    assert sorted(RS.to_dual) == list(range(256))


def test_reed_solomon_corrects_up_to_16_errors():
    rng = np.random.default_rng(2)
    data = bytes(rng.integers(0, 256, 892, dtype=np.uint8))
    block = bytearray(1020)
    for k in range(4):
        block[k::4] = data[k::4] + RS.encode(data[k::4])
    clean = np.frombuffer(bytes(block), np.uint8).copy()
    out, n = RS.decode_frame(clean.copy())
    assert bytes(out) == data and n == 0
    bad = clean.copy()
    for k in range(4):
        pos = rng.choice(255, 16, replace=False)
        bad[pos * 4 + k] ^= rng.integers(1, 256, 16, dtype=np.uint8)
    out, n = RS.decode_frame(bad)
    assert bytes(out) == data and n == 64
    worse = clean.copy()
    worse[np.arange(0, 4 * 20, 4)] ^= 0x55                             # 20 errors in one codeword
    assert RS.decode_frame(worse)[0] is None


def test_viterbi_decodes_noisy_code():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, (3, 500)).astype(np.uint8)
    soft = []
    for row in bits:
        c = lrpt.conv_encode(row).reshape(-1, 2).astype(int)
        s = (1 - 2 * c[:, 0]) + 1j * (1 - 2 * c[:, 1]) + 0.6 * (rng.normal(size=500) + 1j * rng.normal(size=500))
        soft.append(s)
    out = lrpt.viterbi_batch(np.array(soft))
    assert (out[:, :480] == bits[:, :480]).mean() > 0.995


def test_huffman_blocks_roundtrip():
    rng = np.random.default_rng(4)
    zzs = [[int(v) for v in rng.integers(-30, 30, 64) * (rng.random(64) < 0.2)] for _ in range(14)]
    pix, n = lrpt.decode_mcus(encode_blocks(zzs), Q)
    assert n == 14
    q = lrpt.quant_table(Q)
    for b, zz in enumerate(zzs):
        coef = np.zeros(64)
        coef[lrpt.ZIGZAG] = zz
        ref = np.clip(np.round(lrpt.IDCT.T @ (coef * q).reshape(8, 8) @ lrpt.IDCT + 128), 0, 255)
        assert np.array_equal(pix[:, b * 8:b * 8 + 8], ref)


# ------------------------------------------------------------------ end to end
def check_image(res, rows):
    assert set(res.channels) == {64, 65, 66}
    for a, img in res.channels.items():
        assert img.shape == (rows * 8, lrpt.IMAGE_WIDTH)
        for r in range(rows):
            for blk in (0, 50, 195):
                v = img[r * 8 + 4, blk * 8 + 4] if blk % 14 != 3 else None
                if v is not None:
                    assert abs(int(v) - block_value(a, r, blk)) <= 3, (a, r, blk, v)


def test_decode_synthetic_pass(tmp_path):
    path, nframes = make_recording(tmp_path / "m_iq.wav", rows=8, rotate_after=3 * lrpt.FRAME_SYMBOLS)
    res = lrpt.decode_iq(path)
    assert res.stats.frames_ok == nframes
    check_image(res, 8)
    rgb = res.composite()
    assert rgb.shape == (64, lrpt.IMAGE_WIDTH, 3)


def test_noise_only_gives_nothing(tmp_path):
    rng = np.random.default_rng(0)
    x = 0.05 * (rng.normal(size=300_000) + 1j * rng.normal(size=300_000))
    res = lrpt.decode_iq(save_iq(tmp_path / "n_iq.wav", x))
    assert res.channels == {} and res.stats.frames_ok == 0


def test_decode_record_saves_pngs(tmp_path, cfg):
    rec_dir = cfg.recordings_dir
    rec_dir.mkdir(parents=True)
    make_recording(rec_dir / "p_iq.wav", rows=5)
    path = cfg.data_dir / "passes" / "p.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"status": "complete", "mode": "LRPT", "audio_file": "recordings/p.wav",
                                "iq_file": "recordings/p_iq.wav"}), encoding="utf-8")
    res = lrpt.decode_record(cfg, path)
    names = [cfg.path(i["file"]).name for i in res["images"]]
    assert names == ["p_lrpt_221.png", "p_lrpt_ch1.png", "p_lrpt_ch2.png", "p_lrpt_ch3.png"]
    assert all(cfg.path(i["file"]).read_bytes()[:4] == b"\x89PNG" for i in res["images"])
    assert json.loads(path.read_text(encoding="utf-8"))["lrpt"] == res
    assert lrpt.decode_record(cfg, path) == res                     # cached


# ------------------------------------------------------------------ integration
def test_receiver_in_lrpt_mode_records_wideband_iq(tmp_path):
    import time

    from sattrack_sdr.radio.sdr import SdrReceiver, SimSource
    from sattrack_sdr.recorder import SdrRecorder
    rx = SdrReceiver(SimSource(signal_hz=137_900_000, realtime=False))
    rx.set_freq(137_900_000)
    rx.set_mode("LRPT")
    rec = SdrRecorder(rx, save_iq=False)              # LRPT always keeps the IQ
    rx.open()
    try:
        assert rx.lo_hz == 137_900_000                # the LO sits on the signal
        assert rx.demod.passband == (-60_000, 60_000)
        rec.start(tmp_path / "m.wav")
        time.sleep(0.4)
    finally:
        rec.stop()
        rx.close()
    with wave.open(str(tmp_path / "m_iq.wav")) as w:
        assert (w.getframerate(), w.getnchannels()) == (288_000, 2)
        assert w.getnframes() > 288_000 * 0.1
    rx.set_mode("FM")
    assert rx.iq_rate == 48_000 and rx._offset() == rx.lo_offset_hz


def test_weather_satellites_join_the_list(cfg):
    from sattrack_sdr import catalog
    tle = ("METEOR-M2 4\n1 59051U 24039A   26330.50000000  .00000100  00000-0  50000-4 0  9990\n"
           "2 59051  98.7000 100.0000 0005000  90.0000 270.0000 14.22000000 10000\n")
    sel = catalog.build_selection(cfg, [], {}, tle)
    met = next(s for s in sel if s.norad_id == 59051)
    assert (met.mode, met.frequency_hz, met.source, met.name) == ("LRPT", 137_900_000, "weather", "METEOR-M2 4")
    assert cfg.doppler_params("LRPT")["threshold_hz"] == 10


def test_weather_tle_is_merged(cfg):
    from sattrack_sdr.sources import DataStore
    store = DataStore(cfg)
    store.cache.mkdir(parents=True, exist_ok=True)
    store.tle_path.write_text("ISS\n1 a\n2 b", encoding="utf-8")
    store.weather_tle_path.write_text("METEOR\n1 c\n2 d\n", encoding="utf-8")
    assert store.load_tle_text() == "ISS\n1 a\n2 b\nMETEOR\n1 c\n2 d\n"


def test_weather_config_is_validated():
    import copy

    from sattrack_sdr.config import DEFAULTS, validate
    raw = copy.deepcopy(DEFAULTS)
    raw["weather"]["satellites"] = [{"norad_id": 59051, "frequency_hz": 137.9, "mode": "LRPT"}]
    raw["weather"]["tle_url"] = "https://example.org/tle"
    errs = validate(raw)
    assert any("frequency_hz" in e for e in errs) and any("{norad}" in e for e in errs)


def test_lrpt_pass_is_decoded_in_a_background_process(cfg, monkeypatch, tmp_path):
    import subprocess

    from sattrack_sdr.scheduler import Scheduler
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    s = Scheduler.__new__(Scheduler)
    s.cfg, s.dry_run = cfg, False
    s._decode_after_pass(tmp_path / "p.json", {"mode": "LRPT", "iq_file": "recordings/p_iq.wav"})
    s._decode_after_pass(tmp_path / "q.json", {"mode": "FM", "iq_file": "recordings/q_iq.wav"})
    s.dry_run = True
    s._decode_after_pass(tmp_path / "r.json", {"mode": "LRPT", "iq_file": "recordings/r_iq.wav"})
    assert len(calls) == 1
    assert calls[0][1:3] == ["-m", "sattrack_sdr"] and calls[0][-2:] == ["lrpt", str(tmp_path / "p.json")]
