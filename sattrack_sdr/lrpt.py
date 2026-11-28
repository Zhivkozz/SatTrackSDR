"""Meteor-M LRPT decoder for IQ pass recordings (numpy only).

Meteor-M N2-4 sends its MSU-MR imagery as LRPT on 137.9 MHz: QPSK at
72 ksym/s, convolutionally coded (k=7, r=1/2), CCSDS frames with Reed-Solomon
and a JPEG-like compression. The receiver records the Doppler-corrected IQ at
288 kS/s (4 samples per symbol); this module turns it into pictures:

1. QPSK demodulation, block-wise and feed-forward so that it stays fast in
   numpy: coarse frequency from the 4th power spectrum, root-raised-cosine
   matched filter, Oerder-Meyr timing, Viterbi-Viterbi carrier phase.
2. Frame sync on the convolutionally encoded sync word (all 8 QPSK phase /
   I-Q swap ambiguities are tried), then Viterbi decoding of whole frames,
   many frames at a time.
3. CCSDS: derandomization, Reed-Solomon (255,223) x4 in the dual basis,
   virtual channels and M_PDU packet reassembly.
4. MSU-MR packets (APID 64-69): 14 blocks of 8x8 pixels, Huffman + DCT with
   the standard JPEG luminance tables, placed by the packet counter.
"""

from __future__ import annotations

import logging
import math
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

VERSION = 1

SYMBOL_RATE = 72_000
IQ_RATE = 288_000
SPS = IQ_RATE // SYMBOL_RATE            # 4 samples per symbol
RRC_ALPHA = 0.6
HALF_BW_HZ = 60_000                     # one-sided occupied bandwidth (72k * 1.6 / 2 + margin)

ASM = 0x1ACFFC1D
FRAME_BYTES = 1024                      # CADU: 4 sync + 1020 RS-coded bytes
FRAME_SYMBOLS = FRAME_BYTES * 8         # rate 1/2, 2 bits per symbol
DATA_BYTES = 892                        # 1020 - 4 * 32 parity
IMAGE_WIDTH = 1568                      # 196 blocks of 8 pixels
APIDS = range(64, 70)


# =============================================================== demodulator
def rrc_taps(alpha: float = RRC_ALPHA, sps: int = SPS, span: int = 16) -> np.ndarray:
    """Root raised cosine, unity energy, `span` symbols long."""
    t = (np.arange(span * sps + 1) - span * sps / 2) / sps
    h = np.empty_like(t)
    for i, x in enumerate(t):
        if abs(x) < 1e-9:
            h[i] = 1 + alpha * (4 / math.pi - 1)
        elif abs(abs(x) - 1 / (4 * alpha)) < 1e-9:
            h[i] = alpha / math.sqrt(2) * ((1 + 2 / math.pi) * math.sin(math.pi / (4 * alpha))
                                           + (1 - 2 / math.pi) * math.cos(math.pi / (4 * alpha)))
        else:
            h[i] = (math.sin(math.pi * x * (1 - alpha)) + 4 * alpha * x * math.cos(math.pi * x * (1 + alpha))) / (
                math.pi * x * (1 - (4 * alpha * x) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


class QpskDemod:
    """IQ (complex, IQ_RATE) -> soft QPSK symbols (unit RMS, on the diagonals).

    Everything is estimated feed-forward per block, so the work is a few numpy
    calls per thousand symbols. Phase slips of 90 degrees are possible at low
    SNR; the framer resolves the ambiguity again at every frame.
    """

    WINDOW = 1024                       # symbols per timing / normalization window
    PHASE_AVG = 64                      # symbols in the carrier phase average
    MAX_OFFSET_HZ = 6000                # residual carrier search range

    def __init__(self, fs: int = IQ_RATE):
        from sattrack_sdr.dsp import StreamFir
        if fs != IQ_RATE:
            raise ValueError(f"LRPT декодерът очаква {IQ_RATE} S/s, а записът е {fs} S/s")
        self.rrc = StreamFir(rrc_taps())
        self.freq = 0.0                 # carrier offset being removed (Hz)
        self.freq_locked = False
        self._spec: np.ndarray | None = None      # averaged 4th power spectrum
        self._phase = 0.0               # NCO phase (rad)
        self._buf = np.zeros(0, np.complex64)     # filtered samples not yet used
        self._base = 0                  # global index of _buf[0]
        self._next = None               # global position of the next symbol (samples)
        self._timing = None             # smoothed Oerder-Meyr vector
        self._ztail = np.zeros(0, np.complex64)
        self._phi4 = None               # last unwrapped 4x carrier phase
        self.rms = 0.0

    # --- carrier ---
    def _mix(self, x: np.ndarray, freq: float, advance: bool) -> np.ndarray:
        n = np.arange(len(x))
        ph = self._phase + 2 * np.pi * freq / IQ_RATE * n
        y = (x * np.exp(-1j * ph)).astype(np.complex64)
        if advance:
            self._phase = float((self._phase + 2 * np.pi * freq / IQ_RATE * len(x)) % (2 * np.pi))
        return y

    def _estimate_offset(self, x: np.ndarray) -> float | None:
        """Carrier offset of the raw input from the line at 4*offset in x**4.

        The spectra of a few blocks are averaged (the recording is already
        Doppler-corrected, so the offset moves slowly); that finds the line
        down to about the SNR where Viterbi gives up.
        """
        n = 1 << int(math.floor(math.log2(max(len(x), 1))))
        if n < 4096:
            return None
        z = x[:n].astype(np.complex128) ** 4
        sp = np.abs(np.fft.fft(z * np.hanning(n))) ** 2
        f = np.fft.fftfreq(n, 1 / IQ_RATE)
        idx = np.flatnonzero(np.abs(f) <= 4 * self.MAX_OFFSET_HZ)
        sp /= np.median(sp[idx]) or 1.0
        if self._spec is None or len(self._spec) != n:
            self._spec = sp
        else:
            self._spec = 0.7 * self._spec + 0.3 * sp
        sp = self._spec
        k = idx[np.argmax(sp[idx])]
        if sp[k] < 9 * np.median(sp[idx]):
            return None                 # no clear line: no (or too weak) signal
        a, b, c = sp[k - 1], sp[k], sp[(k + 1) % n]
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        return float((f[k] + d * IQ_RATE / n) / 4)

    # --- main ---
    def process(self, iq: np.ndarray) -> np.ndarray:
        if len(iq) == 0:
            return np.zeros(0, np.complex64)
        est = self._estimate_offset(iq)
        if est is not None:
            if not self.freq_locked or abs(est - self.freq) > 300:
                self.freq = est
                self.freq_locked = True
            else:
                self.freq += 0.5 * (est - self.freq)
        y = self.rrc.process(self._mix(iq, self.freq, advance=True))
        self._buf = np.concatenate([self._buf, y])
        out = []
        win = self.WINDOW * SPS
        while True:
            ws = self._window_start()
            if ws + win + 3 > self._base + len(self._buf):
                break
            out.append(self._do_window(ws))
        return np.concatenate(out) if out else np.zeros(0, np.complex64)

    def _window_start(self) -> int:
        win = self.WINDOW * SPS
        if self._next is None:
            return -(-max(self._base, 2) // win) * win
        return int(self._next // win) * win

    def _do_window(self, ws: int) -> np.ndarray:
        win = self.WINDOW * SPS
        b = self._buf
        o = ws - self._base
        seg = b[o:o + win]
        # Oerder-Meyr: the symbol-rate line of |y|^2 gives the timing phase
        e = np.abs(seg) ** 2
        rot = np.array([1, -1j, -1, 1j])               # exp(-j 2 pi n / 4), n = global index
        X = np.sum(e * rot[(np.arange(win) + ws) % 4])
        self._timing = X if self._timing is None else 0.6 * self._timing + 0.4 * X
        n0 = (-np.angle(self._timing) / (2 * np.pi) * SPS) % SPS   # peak position mod 4
        if self._next is None:
            first = ws + n0
        else:
            cand = self._next
            diff = ((ws + n0 - cand) + SPS / 2) % SPS - SPS / 2
            first = cand + diff
        count = int(np.ceil((ws + win - first) / SPS))
        pos = first + SPS * np.arange(max(count, 0))
        self._next = (pos[-1] + SPS) if len(pos) else first
        s = self._interp(pos)
        # drop samples that are no longer needed
        keep_from = int(self._next) - 4
        cut = keep_from - self._base
        if cut > 0:
            self._buf = self._buf[cut:]
            self._base += cut
        return self._carrier(s)

    def _interp(self, pos: np.ndarray) -> np.ndarray:
        """4-point (cubic Lagrange) interpolation of the filtered stream at global positions."""
        if len(pos) == 0:
            return np.zeros(0, np.complex64)
        i = np.floor(pos).astype(np.int64)
        mu = (pos - i)[:, None]
        k = i - self._base
        y = np.stack([self._buf[k - 1], self._buf[k], self._buf[k + 1], self._buf[k + 2]], axis=1)
        c = np.concatenate([
            -mu * (mu - 1) * (mu - 2) / 6, (mu + 1) * (mu - 1) * (mu - 2) / 2,
            -(mu + 1) * mu * (mu - 2) / 2, (mu + 1) * mu * (mu - 1) / 6], axis=1)
        return np.sum(y * c, axis=1).astype(np.complex64)

    def _carrier(self, s: np.ndarray) -> np.ndarray:
        """Viterbi-Viterbi phase: the 4th power removes the QPSK modulation."""
        if len(s) == 0:
            return s
        mag = np.abs(s)
        rms = float(np.sqrt(np.mean(mag ** 2))) or 1.0
        self.rms = rms
        z = (s / rms) ** 4 / np.maximum(mag / rms, 1e-6) ** 3
        L = self.PHASE_AVG
        zz = np.concatenate([self._ztail, z])
        c = np.concatenate([[0], np.cumsum(zz)])
        idx = np.arange(len(self._ztail), len(zz))
        lo = np.maximum(idx - L // 2, 0)
        hi = np.minimum(idx + L // 2 + 1, len(zz))
        avg = (c[hi] - c[lo]) / (hi - lo)
        self._ztail = z[-L:]
        phi4 = np.angle(avg)
        prev = self._phi4 if self._phi4 is not None else phi4[0]
        phi4 = np.unwrap(np.concatenate([[prev], phi4]))[1:]
        self._phi4 = float(phi4[-1])
        theta = (phi4 - np.pi) / 4                      # (1+j)^4 = -4: diagonals give pi
        return (s / rms * np.exp(-1j * theta)).astype(np.complex64)


# =============================================================== convolutional code
POLY_A, POLY_B = 0x4F, 0x6D             # CCSDS 171/133 (octal), newest bit in the LSB


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


def conv_encode(bits: np.ndarray, state: int = 0) -> np.ndarray:
    """Rate 1/2 encoder: one input bit -> (A, B) output bits."""
    out = np.empty(2 * len(bits), np.uint8)
    reg = state
    for i, b in enumerate(bits):
        reg = ((reg << 1) | int(b)) & 0x7F
        out[2 * i] = _parity(reg & POLY_A)
        out[2 * i + 1] = _parity(reg & POLY_B)
    return out


# outputs of the transition into state ns from the predecessor with top bit 0 / 1, as +-1
_NS = np.arange(64)
_SIGN = {}
for _top in (0, 1):
    _reg = (_top << 6) | _NS
    _SIGN[_top] = (np.array([1 - 2 * _parity(int(r) & POLY_A) for r in _reg], np.float32),
                   np.array([1 - 2 * _parity(int(r) & POLY_B) for r in _reg], np.float32))


def viterbi_batch(soft: np.ndarray) -> np.ndarray:
    """Decode many independent rows at once.

    soft: (rows, steps) complex, real = soft A bit, imag = soft B bit
    (positive = 0). Returns (rows, steps) uint8 bits.
    """
    rows, steps = soft.shape
    a0, b0 = _SIGN[0]
    a1, b1 = _SIGN[1]
    metric = np.zeros((rows, 64), np.float32)
    dec = np.empty((steps, rows, 64), bool)
    re = np.ascontiguousarray(soft.real.T, dtype=np.float32)
    im = np.ascontiguousarray(soft.imag.T, dtype=np.float32)
    for t in range(steps):
        r = re[t][:, None]
        q = im[t][:, None]
        m0 = np.repeat(metric[:, :32], 2, axis=1) + (r * a0 + q * b0)
        m1 = np.repeat(metric[:, 32:], 2, axis=1) + (r * a1 + q * b1)
        d = m1 > m0
        metric = np.where(d, m1, m0)
        dec[t] = d
        if (t & 63) == 63:
            metric -= metric.max(axis=1, keepdims=True)
    state = np.argmax(metric, axis=1)
    bits = np.empty((rows, steps), np.uint8)
    rr = np.arange(rows)
    for t in range(steps - 1, -1, -1):
        bits[:, t] = state & 1
        state = (state >> 1) | (dec[t, rr, state].astype(np.int64) << 5)
    return bits


def _asm_symbols() -> np.ndarray:
    """The coded sync word from its 7th bit on (independent of the previous frame)."""
    bits = np.array([(ASM >> (31 - i)) & 1 for i in range(32)], np.uint8)
    c = conv_encode(bits).reshape(-1, 2)[6:].astype(np.int64)
    return ((1 - 2 * c[:, 0]) + 1j * (1 - 2 * c[:, 1])).astype(np.complex64)


ASM_SYMBOLS = _asm_symbols()
ASM_SKIP = 6                            # coded symbols of the sync word not in the pattern


# =============================================================== CCSDS randomizer
def _pn_sequence(n: int) -> np.ndarray:
    s = [1] * 8
    out = np.empty(n, np.uint8)
    for i in range(n):
        b = 0
        for _ in range(8):
            b = (b << 1) | s[0]
            fb = s[0] ^ s[3] ^ s[5] ^ s[7]
            s = s[1:] + [fb]
        out[i] = b
    return out


PN = _pn_sequence(FRAME_BYTES - 4)


# =============================================================== Reed-Solomon (CCSDS)
class ReedSolomon:
    """RS(255,223), GF(2^8) with 0x187, first root 112, primitive element alpha^11,
    symbols in the CCSDS dual basis (Berlekamp)."""

    NROOTS = 32
    FCR = 112
    PRIM = 11

    def __init__(self):
        exp = [0] * 512
        log_ = [0] * 256
        x = 1
        for i in range(255):
            exp[i] = x
            log_[x] = i
            x <<= 1
            if x & 0x100:
                x ^= 0x187
        for i in range(255, 512):
            exp[i] = exp[i - 255]
        self.exp, self.log = exp, log_
        self.EXP = np.array(exp[:255], np.int64)
        self.LOG = np.array(log_, np.int64)
        # dual basis <-> conventional (Karn's ccsds_tab: Taltab / Tal1tab)
        tal = (0x8D, 0xEF, 0xEC, 0x86, 0xFA, 0x99, 0xAF, 0x7B)
        to_dual = np.zeros(256, np.uint8)
        for i in range(256):
            v = 0
            for j in range(8):
                for k in range(8):
                    if i & (1 << k):
                        v ^= tal[7 - k] & (1 << j)
            to_dual[i] = v
        from_dual = np.zeros(256, np.uint8)
        from_dual[to_dual] = np.arange(256, dtype=np.uint8)
        self.to_dual, self.from_dual = to_dual, from_dual
        # syndrome exponents: S_j = sum r_i * g^((FCR+j)(254-i)), g = alpha^PRIM
        j = np.arange(self.NROOTS)[:, None]
        i = np.arange(255)[None, :]
        self._sexp = ((self.FCR + j) * self.PRIM * (254 - i)) % 255
        # generator polynomial (for the encoder used by the tests)
        g = [1]
        for r in range(self.NROOTS):
            root = self.gpow(self.FCR + r)
            ng = [0] * (len(g) + 1)
            for k, c in enumerate(g):
                ng[k] ^= c
                ng[k + 1] ^= self.mul(c, root)
            g = ng
        self.gen = g                    # g[0] = 1 (highest degree first)

    def mul(self, a: int, b: int) -> int:
        return 0 if a == 0 or b == 0 else self.exp[self.log[a] + self.log[b]]

    def div(self, a: int, b: int) -> int:
        return 0 if a == 0 else self.exp[(self.log[a] - self.log[b]) % 255]

    def gpow(self, e: int) -> int:
        return self.exp[(e * self.PRIM) % 255]

    def encode(self, data: bytes) -> bytes:
        """223 data bytes (dual basis) -> 32 parity bytes (dual basis)."""
        d = self.from_dual[np.frombuffer(bytes(data), np.uint8)]
        par = [0] * self.NROOTS
        for byte in d:
            fb = int(byte) ^ par[0]
            par = par[1:] + [0]
            if fb:
                for k in range(self.NROOTS):
                    par[k] ^= self.mul(fb, self.gen[k + 1])
        return bytes(self.to_dual[np.array(par, np.uint8)])

    def syndromes(self, cw: np.ndarray) -> np.ndarray:
        """cw: (..., 255) conventional symbols -> (..., 32) syndromes."""
        lg = self.LOG[cw]
        v = self.EXP[(lg[..., None, :] + self._sexp) % 255] * (cw[..., None, :] != 0)
        return np.bitwise_xor.reduce(v, axis=-1)

    def correct(self, cw: np.ndarray, S: np.ndarray) -> int:
        """Correct one conventional codeword in place; returns errors fixed or -1."""
        S = [int(x) for x in S]
        C, B = [1], [1]
        L, m, b = 0, 1, 1
        for n in range(self.NROOTS):
            d = S[n]
            for i in range(1, L + 1):
                if i < len(C):
                    d ^= self.mul(C[i], S[n - i])
            if d == 0:
                m += 1
                continue
            coef = self.div(d, b)
            T = C[:]
            need = len(B) + m
            if len(C) < need:
                C += [0] * (need - len(C))
            for i, bi in enumerate(B):
                C[i + m] ^= self.mul(coef, bi)
            if 2 * L <= n:
                L, B, b, m = n + 1 - L, T, d, 1
            else:
                m += 1
        while len(C) > 1 and C[-1] == 0:
            C.pop()
        if L > self.NROOTS // 2 or len(C) - 1 != L:
            return -1
        # Chien search: Lambda(g^-p) == 0 -> error at index 254 - p
        locs = []
        for p in range(255):
            x = 0
            for k, c in enumerate(C):
                if c:
                    x ^= self.exp[(self.log[c] - k * p * self.PRIM) % 255]
            if x == 0:
                locs.append(p)
        if len(locs) != L:
            return -1
        # Omega = S * Lambda mod x^32
        om = [0] * self.NROOTS
        for i, si in enumerate(S):
            if si:
                for k, c in enumerate(C):
                    if i + k < self.NROOTS and c:
                        om[i + k] ^= self.mul(si, c)
        for p in locs:
            xinv = (-p * self.PRIM) % 255             # log of X^-1
            num = 0
            for k, o in enumerate(om):
                if o:
                    num ^= self.exp[(self.log[o] + k * xinv) % 255]
            den = 0
            for k in range(1, len(C), 2):
                if C[k]:
                    den ^= self.exp[(self.log[C[k]] + (k - 1) * xinv) % 255]
            if den == 0:
                return -1
            # e = X^(1-FCR) * Omega(X^-1) / Lambda'(X^-1)
            e = self.mul(self.exp[((1 - self.FCR) * p * self.PRIM) % 255], self.div(num, den))
            cw[254 - p] ^= e
        return len(locs)

    def decode_frame(self, block: np.ndarray) -> tuple[np.ndarray | None, int]:
        """1020 interleaved bytes (depth 4, dual basis) -> (892 data bytes or None, errors)."""
        cws = self.from_dual[block.reshape(255, 4).T].astype(np.int64)    # (4, 255)
        S = self.syndromes(cws)
        total = 0
        for k in range(4):
            if S[k].any():
                n = self.correct(cws[k], S[k])
                if n < 0:
                    return None, -1
                total += n
        out = self.to_dual[cws.T.reshape(-1).astype(np.uint8)]
        return out[:DATA_BYTES], total


# =============================================================== framer
@dataclass
class Stats:
    symbols: int = 0
    sync_frames: int = 0                # frames found in the symbol stream
    frames_ok: int = 0                  # frames that passed Reed-Solomon
    rs_errors: int = 0                  # bytes corrected
    packets: int = 0
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return {"symbols": self.symbols, "sync_frames": self.sync_frames, "frames_ok": self.frames_ok,
                "rs_errors": self.rs_errors, "packets": self.packets, "seconds": round(self.seconds, 1)}


class Framer:
    """Soft symbols -> CADU frames (892 data bytes after RS)."""

    PAD = 32                            # symbols of Viterbi warm-up / tail around each frame
    BATCH = 96                          # frames decoded together
    FLYWHEEL = 4                        # frames decoded at the predicted spot without a sync

    def __init__(self, stats: Stats):
        self.stats = stats
        self.rs = ReedSolomon()
        self._buf = np.zeros(0, np.complex64)
        self._base = 0                  # global symbol index of _buf[0]
        self._expect: int | None = None # global index of the next frame start
        self._variant = 0
        self._misses = 0
        self._pending: list[np.ndarray] = []

    @staticmethod
    def _apply(s: np.ndarray, v: int) -> np.ndarray:
        """Variant v (0-7): optional conjugation, then rotation by -v*90 degrees."""
        if v >= 4:
            s = np.conj(s)
        return s * (1j ** (-(v % 4)))

    def _correlate(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Normalized sync correlation for every start in s: (score, variant)."""
        p = ASM_SYMBOLS
        n = len(s) - len(p) + 1
        if n <= 0:
            return np.zeros(0), np.zeros(0, int)
        size = 1 << int(math.ceil(math.log2(len(s) + len(p))))
        P = np.conj(np.fft.fft(p, size))
        c1 = np.fft.ifft(np.fft.fft(s, size) * P)[:n]
        c2 = np.fft.ifft(np.fft.fft(np.conj(s), size) * P)[:n]
        cs = np.concatenate([[0], np.cumsum(np.abs(s))])
        norm = (cs[len(p):len(p) + n] - cs[:n]) * np.sqrt(2) + 1e-9
        a1, a2 = np.abs(c1) / norm, np.abs(c2) / norm
        use2 = a2 > a1
        c = np.where(use2, c2, c1)
        rot = np.round(np.angle(c) / (np.pi / 2)).astype(int) % 4
        return np.maximum(a1, a2), rot + 4 * use2

    def feed(self, sym: np.ndarray) -> list[np.ndarray]:
        self._buf = np.concatenate([self._buf, sym])
        self.stats.symbols += len(sym)
        need = FRAME_SYMBOLS + 2 * self.PAD + 64
        while True:
            if self._expect is None:
                if len(self._buf) < 3 * FRAME_SYMBOLS + 64:
                    break
                # 26 symbols alone match noise now and then: a sync word must be
                # followed by two more, exactly a frame apart
                score, var = self._correlate(self._buf[:3 * FRAME_SYMBOLS + 64])
                F = FRAME_SYMBOLS
                ok = score[:F + 8] > 0.65
                for j in (1, 2):
                    near = np.maximum.reduce([score[j * F - 2 + k:j * F + F + 6 + k] for k in range(5)])
                    ok &= near > 0.55
                hits = np.flatnonzero(ok)
                hits = hits[hits - ASM_SKIP >= self.PAD]       # room for the Viterbi warm-up
                if len(hits) == 0:
                    self._buf = self._buf[FRAME_SYMBOLS:]
                    self._base += FRAME_SYMBOLS
                    continue
                h = hits[0]
                self._expect = self._base + h - ASM_SKIP
                self._variant = int(var[h])
                self._misses = 0
            start = self._expect - self._base
            if start + need > len(self._buf):
                break
            lo = start + ASM_SKIP - 4
            score, var = self._correlate(self._buf[lo:lo + 8 + len(ASM_SYMBOLS)])
            k = int(np.argmax(score)) if len(score) else 0
            if len(score) and score[k] > 0.55:
                start = lo + k - ASM_SKIP
                self._variant = int(var[k])
                self._misses = 0
            else:
                self._misses += 1
            if self._misses > self.FLYWHEEL:
                self._expect = None
                drop = max(start, 0)
                self._buf = self._buf[drop:]
                self._base += drop
                continue
            seg = self._buf[start - self.PAD:start + FRAME_SYMBOLS + self.PAD]
            self._pending.append(self._apply(seg, self._variant))
            self.stats.sync_frames += 1
            nxt = start + FRAME_SYMBOLS
            self._expect = self._base + nxt
            drop = nxt - self.PAD - 8
            self._buf = self._buf[drop:]
            self._base += drop
        out = []
        if len(self._pending) >= self.BATCH:
            out = self._decode_pending()
        return out

    def flush(self) -> list[np.ndarray]:
        return self._decode_pending()

    def _decode_pending(self) -> list[np.ndarray]:
        if not self._pending:
            return []
        rows = np.stack(self._pending)
        self._pending = []
        bits = viterbi_batch(rows)[:, self.PAD:self.PAD + FRAME_SYMBOLS]
        frames = np.packbits(bits, axis=1)                      # (n, 1024)
        out = []
        asm = np.frombuffer(ASM.to_bytes(4, "big"), np.uint8)
        for f in frames:
            if np.unpackbits(f[:4] ^ asm).sum() > 6:
                continue
            data, nerr = self.rs.decode_frame(f[4:] ^ PN)
            if data is None:
                continue
            self.stats.frames_ok += 1
            self.stats.rs_errors += nerr
            out.append(data)
        return out


# =============================================================== CCSDS packets
@dataclass
class Packet:
    apid: int
    seq: int
    data: bytes


class Demux:
    """VCDU (M_PDU) -> CCSDS space packets, one reassembly buffer per virtual channel."""

    def __init__(self):
        self._vc: dict[int, dict] = {}

    def feed(self, d: np.ndarray) -> list[Packet]:
        d = bytes(d)
        vcid = d[1] & 0x3F
        if vcid in (0, 63):
            return []
        counter = (d[2] << 16) | (d[3] << 8) | d[4]
        fhp = ((d[8] & 0x07) << 8) | d[9]
        zone = d[10:DATA_BYTES]
        st = self._vc.setdefault(vcid, {"last": None, "buf": None})
        if st["last"] is not None and counter != (st["last"] + 1) & 0xFFFFFF:
            st["buf"] = None                            # frames lost: the packet in progress is gone
        st["last"] = counter
        if st["buf"] is None:
            if fhp >= len(zone):
                return []
            st["buf"] = bytearray(zone[fhp:])
        else:
            buf = st["buf"]
            if fhp < len(zone) and len(buf) >= 6:
                need = 6 + ((buf[4] << 8) | buf[5]) + 1 - len(buf)
                if need != fhp:                         # inconsistent: resync on the header pointer
                    st["buf"] = bytearray(zone[fhp:])
                else:
                    buf += zone
            else:
                buf += zone
        out = []
        buf = st["buf"]
        while len(buf) >= 6:
            total = 6 + ((buf[4] << 8) | buf[5]) + 1
            if len(buf) < total:
                break
            apid = ((buf[0] & 0x07) << 8) | buf[1]
            seq = ((buf[2] & 0x3F) << 8) | buf[3]
            if apid != 0x7FF:
                out.append(Packet(apid, seq, bytes(buf[6:total])))
            del buf[:total]
        return out


# =============================================================== MSU-MR images
def _zigzag() -> np.ndarray:
    order = sorted(((x + y, y if (x + y) % 2 else x, y * 8 + x) for y in range(8) for x in range(8)))
    return np.array([p for _, _, p in order])


ZIGZAG = _zigzag()                      # zigzag index -> natural (row-major) index
STD_QUANT = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)

DC_BITS = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
DC_VALS = tuple(range(12))
AC_BITS = (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D)
AC_VALS = (
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA)


def huffman_codes(bits, vals) -> dict[int, tuple[int, int]]:
    """Canonical JPEG Huffman codes: value -> (code, length)."""
    out, code, k = {}, 0, 0
    for length, n in enumerate(bits, 1):
        for _ in range(n):
            out[vals[k]] = (code, length)
            code += 1
            k += 1
        code <<= 1
    return out


def _lut(bits, vals) -> list:
    """16-bit peek table: next 16 bits -> (length, value)."""
    lut = [(0, 0)] * 65536
    for v, (code, length) in huffman_codes(bits, vals).items():
        lo = code << (16 - length)
        for x in range(lo, lo + (1 << (16 - length))):
            lut[x] = (length, v)
    return lut


DC_LUT = _lut(DC_BITS, DC_VALS)
AC_LUT = _lut(AC_BITS, AC_VALS)


def _idct_matrix() -> np.ndarray:
    c = np.array([[(math.sqrt(0.5) if u == 0 else 1.0) * math.cos((2 * x + 1) * u * math.pi / 16) / 2
                   for x in range(8)] for u in range(8)])
    return c


IDCT = _idct_matrix()


def quant_table(q: int) -> np.ndarray:
    """Meteor quality factor -> dequantization table in natural order."""
    f = 5000.0 / q if 20 < q < 50 else 200.0 - 2 * q
    return np.maximum(np.round(f / 100 * STD_QUANT), 1)


def _extend(v: int, size: int) -> int:
    return v - (1 << size) + 1 if v < (1 << (size - 1)) else v


def decode_mcus(data: bytes, q: int, count: int = 14) -> tuple[np.ndarray, int]:
    """Huffman-decode up to `count` 8x8 blocks; returns ((8, 8*count) pixels, blocks decoded)."""
    if q <= 0 or q > 100:
        return np.zeros((8, 8 * count), np.uint8), 0
    bits = "".join(f"{b:08b}" for b in data) + "0" * 32
    nbits = len(data) * 8
    pos = 0
    coefs = np.zeros((count, 64))
    prev_dc = 0
    done = 0
    try:
        for blk in range(count):
            ln, cat = DC_LUT[int(bits[pos:pos + 16], 2)]
            if ln == 0:
                break
            pos += ln
            diff = _extend(int(bits[pos:pos + cat], 2), cat) if cat else 0
            pos += cat
            prev_dc += diff
            zz = [0] * 64
            zz[0] = prev_dc
            k = 1
            while k < 64:
                ln, rs = AC_LUT[int(bits[pos:pos + 16], 2)]
                if ln == 0:
                    raise ValueError("bad AC code")
                pos += ln
                run, size = rs >> 4, rs & 15
                if size == 0:
                    if run == 15:
                        k += 16
                        continue
                    break                                   # end of block
                k += run
                if k > 63:
                    raise ValueError("AC overflow")
                zz[k] = _extend(int(bits[pos:pos + size], 2), size)
                pos += size
                k += 1
            if pos > nbits:
                break
            coefs[blk, ZIGZAG] = zz
            done += 1
    except ValueError:
        pass
    dq = coefs[:done] * quant_table(q)
    blocks = IDCT.T @ dq.reshape(-1, 8, 8) @ IDCT + 128
    pix = np.zeros((8, 8 * count), np.uint8)
    if done:
        pix[:, :8 * done] = np.clip(np.round(blocks), 0, 255).astype(np.uint8).transpose(1, 0, 2).reshape(8, -1)
    return pix, done


@dataclass
class Segment:
    apid: int
    seq: int                            # unwrapped packet counter
    mcu: int                            # index of the first block in the line (0, 14, ..., 182)
    pixels: np.ndarray = field(repr=False)


class ImageBuilder:
    def __init__(self):
        self.segments: list[Segment] = []
        self._last_seq: int | None = None
        self._wrap = 0

    def add(self, p: Packet) -> None:
        if p.apid not in APIDS or len(p.data) < 15:
            return
        seq = p.seq + self._wrap
        if self._last_seq is not None and seq < self._last_seq - 8192:
            self._wrap += 16384
            seq += 16384
        self._last_seq = seq
        mcu, q = p.data[8], p.data[13]
        if mcu % 14 or mcu > 182:
            return
        pix, n = decode_mcus(p.data[14:], q)
        if n:
            self.segments.append(Segment(p.apid, seq, mcu, pix))

    def images(self) -> dict[int, np.ndarray]:
        """APID -> grey image (rows of 8 lines placed by the packet counter)."""
        if not self.segments:
            return {}
        seq = np.array([s.seq for s in self.segments])
        mcu = np.array([s.mcu // 14 for s in self.segments])
        apid = np.array([s.apid for s in self.segments])
        # packets per scan row: 14 per active channel + 1 telemetry (43 with three channels)
        diffs = []
        for a in set(apid.tolist()):
            for m in range(14):
                sel = np.sort(seq[(apid == a) & (mcu == m)])
                diffs += np.diff(sel).tolist()
        diffs = [d for d in diffs if 14 < d < 200]
        period = int(np.bincount(diffs).argmax()) if diffs else 43
        phase = {}
        for a in set(apid.tolist()):
            r = (seq[apid == a] - mcu[apid == a]) % period
            phase[a] = int(np.bincount(r, minlength=period).argmax())
        # the channel that opens a scan row gives the smallest spread of channel offsets
        best = min(phase, key=lambda ref: max((phase[a] - phase[ref]) % period for a in phase))
        p0 = phase[best]
        rows = np.empty(len(seq), np.int64)
        for a in phase:
            sel = apid == a
            off = (phase[a] - p0) % period
            rows[sel] = np.round((seq[sel] - mcu[sel] - p0 - off) / period).astype(np.int64)
        med = np.median(rows)
        ok = np.abs(rows - med) < 4000                  # corrupt counters would make huge pictures
        rows = rows - rows[ok].min()
        height = int(rows[ok].max()) + 1
        out = {}
        for a in sorted(phase):
            img = np.zeros((height * 8, IMAGE_WIDTH), np.uint8)
            filled = np.zeros(height, bool)
            for s, r, good in zip(self.segments, rows, ok):
                if s.apid == a and good:
                    img[r * 8:r * 8 + 8, s.mcu * 8:s.mcu * 8 + 112] = s.pixels
                    filled[r] = True
            if filled.sum() >= 4:
                out[a] = img
        return out


# =============================================================== file level
@dataclass
class Result:
    channels: dict[int, np.ndarray]
    stats: Stats

    def composite(self) -> np.ndarray | None:
        """RGB '221' picture (R = G = channel 2, B = channel 1) when both are present."""
        c1, c2 = self.channels.get(64), self.channels.get(65)
        if c1 is None or c2 is None:
            return None
        return np.stack([c2, c2, c1], axis=-1)


def read_iq(path: Path, chunk: int = 1 << 16):
    """Yield complex64 blocks of a stereo int16 IQ WAV."""
    with wave.open(str(path)) as w:
        if w.getnchannels() != 2 or w.getsampwidth() != 2:
            raise ValueError("очаква се стерео 16-битов IQ WAV")
        rate = w.getframerate()
        yield rate
        while True:
            raw = w.readframes(chunk)
            if not raw:
                break
            a = np.frombuffer(raw, "<i2").astype(np.float32).reshape(-1, 2) / 32768
            yield (a[:, 0] + 1j * a[:, 1]).astype(np.complex64)


def decode_iq(path: Path, progress: Callable[[float], None] | None = None) -> Result:
    """Decode a 288 kS/s IQ WAV of a Meteor pass."""
    stats = Stats()
    it = read_iq(Path(path))
    rate = next(it)
    total = max(1, Path(path).stat().st_size // 4)
    demod = QpskDemod(rate)
    framer = Framer(stats)
    demux = Demux()
    images = ImageBuilder()

    def handle(frames):
        for f in frames:
            for p in demux.feed(f):
                stats.packets += 1
                images.add(p)

    done = 0
    for block in it:
        done += len(block)
        handle(framer.feed(demod.process(block)))
        if progress:
            progress(min(1.0, done / total))
    handle(framer.flush())
    stats.seconds = done / rate
    res = Result(images.images(), stats)
    log.info("LRPT в %s: %d кадъра (%d с RS), %d пакета, канали %s", Path(path).name, stats.sync_frames,
             stats.frames_ok, stats.packets, sorted(res.channels) or "-")
    return res


def decode_record(cfg, rec_path: Path, force: bool = False) -> dict | None:
    """Decode a Meteor pass, save the pictures next to the IQ file and cache the
    list in the pass JSON (like sstv.decode_record)."""
    from sattrack_sdr.fsutil import atomic_write_json, read_json
    from sattrack_sdr.sstv import _rel, write_png
    rec = read_json(rec_path, {}) or {}
    if rec.get("status") == "in_progress" or not rec.get("iq_file"):
        return None
    iq = cfg.path(rec["iq_file"])
    if not iq.exists():
        return None
    old = rec.get("lrpt")
    if (not force and old and old.get("version") == VERSION and old.get("iq_size") == iq.stat().st_size
            and all(cfg.path(i["file"]).exists() for i in old.get("images", []))):
        return old
    for i in (old or {}).get("images", []):
        cfg.path(i["file"]).unlink(missing_ok=True)
    res = decode_iq(iq)
    stem = iq.stem[:-3] if iq.stem.endswith("_iq") else iq.stem
    images = []
    rgb = res.composite()
    if rgb is not None:
        png = write_png(iq.with_name(f"{stem}_lrpt_221.png"), rgb)
        images.append({"file": _rel(cfg, png), "mode": "RGB 221", "rows": int(rgb.shape[0])})
    for apid, img in sorted(res.channels.items()):
        png = write_png(iq.with_name(f"{stem}_lrpt_ch{apid - 63}.png"), img)
        images.append({"file": _rel(cfg, png), "mode": f"канал {apid - 63} (APID {apid})",
                       "rows": int(img.shape[0])})
    result = {"version": VERSION, "iq_size": iq.stat().st_size, "images": images, "stats": res.stats.as_dict()}
    rec = read_json(rec_path, {}) or rec
    rec["lrpt"] = result
    atomic_write_json(rec_path, rec)
    return result
