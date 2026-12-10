"""Real-baseband OFDM physical layer (QPSK / 16-QAM / 64-QAM) for Protocol v4."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.signal import fftconvolve

from .dsp import DSPError, generate_chirp
from .profiles import AudioProfile, ConvCodeRate, OfdmParams

OFDM_HEADER_LEN = 32
_HEADER_QPSK_SYMS = OFDM_HEADER_LEN * 4  # 128 QPSK subcarriers
PILOT_AMPLITUDE = 1.2
_PRBS_PERIOD = 512

# Gray-coded unit-average-energy PAM axis LUTs
_PAM4_LEVELS = np.array([-3.0, -1.0, 3.0, 1.0], dtype=np.float64) / math.sqrt(10.0)
# Index = (b0<<2)|(b1<<1)|b2: 000:-7, 001:-5, 010:-1, 011:-3, 100:+7, 101:+5, 110:+1, 111:+3
_PAM8_LEVELS = np.array(
    [-7.0, -5.0, -1.0, -3.0, 7.0, 5.0, 1.0, 3.0], dtype=np.float64
) / math.sqrt(42.0)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT10 = math.sqrt(10.0)
_SQRT42 = math.sqrt(42.0)

# =========================================================
# K=5 (16-state) Convolutional Inner Code (g0=29, g1=19, d_free=7)
# =========================================================

_CONV_G0 = 0b11101
_CONV_G1 = 0b10011
_CONV_N_STATES = 16
_CONV_TAIL_BITS = 4

_CONV_NEXT_STATE = np.zeros((_CONV_N_STATES, 2), dtype=np.int32)
_CONV_OUT_BITS = np.zeros((_CONV_N_STATES, 2, 2), dtype=np.uint8)
for _s in range(_CONV_N_STATES):
    for _inp in (0, 1):
        _reg = (_s << 1) | _inp
        _CONV_NEXT_STATE[_s, _inp] = _reg & 0xF
        _CONV_OUT_BITS[_s, _inp, 0] = bin(_reg & _CONV_G0).count("1") & 1
        _CONV_OUT_BITS[_s, _inp, 1] = bin(_reg & _CONV_G1).count("1") & 1

_CONV_PREV_STATES = np.zeros((_CONV_N_STATES, 2), dtype=np.int32)
_CONV_PREV_OUTS = np.zeros((_CONV_N_STATES, 2, 2), dtype=np.float64)
for _ns in range(_CONV_N_STATES):
    _inp = _ns & 1
    _p0 = _ns >> 1
    _p1 = (_ns >> 1) | 8
    _CONV_PREV_STATES[_ns, 0] = _p0
    _CONV_PREV_STATES[_ns, 1] = _p1
    _CONV_PREV_OUTS[_ns, 0] = 1.0 - 2.0 * _CONV_OUT_BITS[_p0, _inp]
    _CONV_PREV_OUTS[_ns, 1] = 1.0 - 2.0 * _CONV_OUT_BITS[_p1, _inp]

_PUNCTURE_PATTERNS: dict[ConvCodeRate, tuple[int, ...] | None] = {
    "none": None,
    "1/2": None,
    "2/3": (1, 1, 1, 0),
    "3/4": (1, 1, 1, 0, 0, 1),
}


def _conv_encode_bits(bits: np.ndarray, rate: ConvCodeRate) -> np.ndarray:
    """Encode 1D uint8 bit array with K=5 rate-1/2 (optionally punctured) conv code."""
    if rate == "none":
        return bits
    padded = np.concatenate((bits, np.zeros(_CONV_TAIL_BITS, dtype=np.uint8)))
    n = len(padded)
    out = np.empty(n * 2, dtype=np.uint8)
    state = 0
    for i in range(n):
        b = int(padded[i])
        out[2 * i] = _CONV_OUT_BITS[state, b, 0]
        out[2 * i + 1] = _CONV_OUT_BITS[state, b, 1]
        state = int(_CONV_NEXT_STATE[state, b])
    pat = _PUNCTURE_PATTERNS[rate]
    if pat is not None:
        pat_arr = np.array(pat, dtype=bool)
        mask = np.tile(pat_arr, (len(out) + len(pat_arr) - 1) // len(pat_arr))[: len(out)]
        return out[mask]
    return out


def _viterbi_decode_soft(
    llrs: np.ndarray,
    n_info_bits: int,
    rate: ConvCodeRate,
) -> np.ndarray:
    """Soft-decision Viterbi decoder (LLR > 0 favors bit 0, LLR < 0 favors bit 1)."""
    if rate == "none":
        return (llrs[:n_info_bits] < 0.0).astype(np.uint8)

    n_total = n_info_bits + _CONV_TAIL_BITS
    pat = _PUNCTURE_PATTERNS[rate]
    if pat is not None:
        pat_arr = np.array(pat, dtype=bool)
        mask = np.tile(pat_arr, (n_total * 2 + len(pat_arr) - 1) // len(pat_arr))[
            : n_total * 2
        ]
        full_llr = np.zeros(n_total * 2, dtype=np.float64)
        n_kept = int(np.sum(mask))
        full_llr[mask] = llrs[:n_kept]
    else:
        full_llr = llrs[: n_total * 2]

    pairs = full_llr.reshape(n_total, 2)
    bm0 = pairs @ _CONV_PREV_OUTS[:, 0, :].T  # (n_total, 16)
    bm1 = pairs @ _CONV_PREV_OUTS[:, 1, :].T  # (n_total, 16)

    p0 = _CONV_PREV_STATES[:, 0]
    p1 = _CONV_PREV_STATES[:, 1]
    pm = np.full(_CONV_N_STATES, -1e18, dtype=np.float64)
    pm[0] = 0.0
    tb = np.empty((n_total, _CONV_N_STATES), dtype=np.uint8)

    for t in range(n_total):
        m0 = pm[p0] + bm0[t]
        m1 = pm[p1] + bm1[t]
        take1 = m1 > m0
        tb[t] = take1
        pm = np.where(take1, m1, m0)

    state = 0
    dec = np.empty(n_total, dtype=np.uint8)
    for t in range(n_total - 1, -1, -1):
        dec[t] = state & 1
        state = int(p1[state] if tb[t, state] else p0[state])
    return dec[:n_info_bits]


@lru_cache(maxsize=64)
def _bit_interleave_perm(length: int) -> np.ndarray:
    """Deterministic bit-level permutation spreading coded bits across frequency & time."""
    rng = np.random.default_rng((0x1F3D5B79 ^ (length * 2654435761)) & 0xFFFFFFFF)
    return rng.permutation(length)


@dataclass(frozen=True)
class _OfdmTables:
    active_bins: np.ndarray        # (N_act,) int64 FFT bin indices
    pilot_rel_idx: np.ndarray      # (N_pil,) int64 indices into active_bins
    data_rel_idx: np.ndarray       # (N_dat,) int64 indices into active_bins
    pilot_bins: np.ndarray         # (N_pil,) int64 FFT bin indices
    train_freq: np.ndarray         # (N_act,) complex128 BPSK training symbols
    train_time: np.ndarray         # (N_fft,) float64 unit-RMS time-domain training symbol
    prbs_table: np.ndarray         # (_PRBS_PERIOD, N_act) float64 {-1.0, +1.0}
    pad_bits_pool: np.ndarray      # deterministic PRBS padding bits for trailing symbol
    taper_up: np.ndarray           # (W,) float64 raised-cosine fade-in
    taper_down: np.ndarray         # (W,) float64 raised-cosine fade-out
    ifft_norm: float               # N_fft / sqrt(2 * N_act)
    tx_scale: float                # fixed amplitude scale before user `amplitude`


@dataclass
class OfdmFrameState:
    """Mutable per-frame equalizer and SFO tracking state across header & body."""

    pos_int: int                   # FFT start index for the NEXT symbol to demodulate
    pending_delta_int: int         # Integer sample slip applied to reach `pos_int`
    H_est: np.ndarray              # (N_act,) complex128 channel estimate aligned to previous sym
    accum_drift: float             # Cumulative fractional sample drift in [-0.5, 0.5]
    sfo_rate: float                # Smoothed SFO in samples/symbol
    next_sym_idx: int              # Data/pilot symbol index (0 = header, 1+ = body)


@lru_cache(maxsize=16)
def _get_ofdm_tables(ofdm: OfdmParams) -> _OfdmTables:
    k_min, k_max = ofdm.active_bin_range
    active_bins = np.arange(k_min, k_max + 1, dtype=np.int64)
    n_act = len(active_bins)
    pilot_mask = ((active_bins - k_min) % ofdm.pilot_stride) == 0
    pilot_rel_idx = np.flatnonzero(pilot_mask).astype(np.int64)
    data_rel_idx = np.flatnonzero(~pilot_mask).astype(np.int64)
    pilot_bins = active_bins[pilot_rel_idx]
    ifft_norm = ofdm.fft_size / math.sqrt(2.0 * n_act)

    # Search 64 deterministic BPSK seeds to pick a low-PAPR training symbol
    best_papr = float("inf")
    best_train_freq = np.ones(n_act, dtype=np.complex128)
    best_train_time = np.zeros(ofdm.fft_size, dtype=np.float64)
    base_seed = (ofdm.fft_size * 10007 + k_min * 313 + k_max * 17) & 0xFFFFFFFF
    spec = np.zeros(ofdm.fft_size // 2 + 1, dtype=np.complex128)

    for s in range(64):
        rng = np.random.default_rng(base_seed + s)
        seq = np.where(rng.integers(0, 2, size=n_act) == 1, 1.0, -1.0)
        spec.fill(0.0)
        spec[active_bins] = seq
        u = np.fft.irfft(spec, n=ofdm.fft_size) * ifft_norm
        rms = float(np.sqrt(np.mean(u * u))) + 1e-12
        papr = float(np.max(np.abs(u))) / rms
        if papr < best_papr:
            best_papr = papr
            best_train_freq = seq.astype(np.complex128)
            best_train_time = u

    # Deterministic per-symbol PRBS ±1 phase mask
    prbs_rng = np.random.default_rng(base_seed ^ 0x5A3C9E17)
    prbs_table = np.where(
        prbs_rng.integers(0, 2, size=(_PRBS_PERIOD, n_act)) == 1, 1.0, -1.0
    ).astype(np.float64)

    # Deterministic PRBS padding pool for partial trailing OFDM symbols
    pad_bits_pool = prbs_rng.integers(0, 2, size=len(data_rel_idx) * 6, dtype=np.uint8)

    w = ofdm.window_taper_samples
    if w > 0:
        n = np.arange(w, dtype=np.float64)
        taper_up = 0.5 * (1.0 - np.cos(np.pi * (n + 0.5) / w))
        taper_down = taper_up[::-1].copy()
    else:
        taper_up = np.empty(0, dtype=np.float64)
        taper_down = np.empty(0, dtype=np.float64)

    # Constant frame-wide gain factor so 16-QAM/64-QAM amplitudes stay invariant
    tx_scale = 1.0 / (ofdm.cfr_clip_sigma * 1.12)

    return _OfdmTables(
        active_bins=active_bins,
        pilot_rel_idx=pilot_rel_idx,
        data_rel_idx=data_rel_idx,
        pilot_bins=pilot_bins,
        train_freq=best_train_freq,
        train_time=best_train_time,
        prbs_table=prbs_table,
        pad_bits_pool=pad_bits_pool,
        taper_up=taper_up,
        taper_down=taper_down,
        ifft_norm=ifft_norm,
        tx_scale=tx_scale,
    )


def _bits_to_qam(bits: np.ndarray, modulation: str) -> np.ndarray:
    """Map a 1D uint8 bit array (0/1) to Gray-coded unit-energy QAM symbols."""
    if modulation == "qpsk":
        pairs = bits.reshape(-1, 2)
        i_val = np.where(pairs[:, 0] == 0, _INV_SQRT2, -_INV_SQRT2)
        q_val = np.where(pairs[:, 1] == 0, _INV_SQRT2, -_INV_SQRT2)
        return (i_val + 1j * q_val).astype(np.complex128)
    if modulation == "16qam":
        quads = bits.reshape(-1, 4)
        i_idx = (quads[:, 0] << 1) | quads[:, 1]
        q_idx = (quads[:, 2] << 1) | quads[:, 3]
        return (_PAM4_LEVELS[i_idx] + 1j * _PAM4_LEVELS[q_idx]).astype(np.complex128)
    if modulation == "64qam":
        hexs = bits.reshape(-1, 6)
        i_idx = (hexs[:, 0] << 2) | (hexs[:, 1] << 1) | hexs[:, 2]
        q_idx = (hexs[:, 3] << 2) | (hexs[:, 4] << 1) | hexs[:, 5]
        return (_PAM8_LEVELS[i_idx] + 1j * _PAM8_LEVELS[q_idx]).astype(np.complex128)
    raise ValueError(f"Unsupported OFDM modulation: {modulation}")


def _qam_to_bits(symbols: np.ndarray, modulation: str) -> np.ndarray:
    """Hard-decision Gray demapping from equalized QAM symbols to uint8 bits."""
    re = np.real(symbols)
    im = np.imag(symbols)
    n = len(symbols)
    if modulation == "qpsk":
        bits = np.empty((n, 2), dtype=np.uint8)
        bits[:, 0] = (re < 0.0).astype(np.uint8)
        bits[:, 1] = (im < 0.0).astype(np.uint8)
        return bits.ravel()
    if modulation == "16qam":
        vi = re * _SQRT10
        vq = im * _SQRT10
        bits = np.empty((n, 4), dtype=np.uint8)
        bits[:, 0] = (vi >= 0.0).astype(np.uint8)
        bits[:, 1] = (np.abs(vi) < 2.0).astype(np.uint8)
        bits[:, 2] = (vq >= 0.0).astype(np.uint8)
        bits[:, 3] = (np.abs(vq) < 2.0).astype(np.uint8)
        return bits.ravel()
    if modulation == "64qam":
        vi = re * _SQRT42
        vq = im * _SQRT42
        bits = np.empty((n, 6), dtype=np.uint8)
        bits[:, 0] = (vi >= 0.0).astype(np.uint8)
        bits[:, 1] = (np.abs(vi) < 4.0).astype(np.uint8)
        bits[:, 2] = (np.abs(np.abs(vi) - 4.0) < 2.0).astype(np.uint8)
        bits[:, 3] = (vq >= 0.0).astype(np.uint8)
        bits[:, 4] = (np.abs(vq) < 4.0).astype(np.uint8)
        bits[:, 5] = (np.abs(np.abs(vq) - 4.0) < 2.0).astype(np.uint8)
        return bits.ravel()
    raise ValueError(f"Unsupported OFDM modulation: {modulation}")


def _qam_to_soft_llrs(
    symbols: np.ndarray,
    csi: np.ndarray,
    modulation: str,
) -> np.ndarray:
    """Compute CSI-weighted soft bit LLRs (>0 favors bit 0, <0 favors bit 1)."""
    re = np.real(symbols)
    im = np.imag(symbols)
    n = len(symbols)
    if modulation == "qpsk":
        llrs = np.empty((n, 2), dtype=np.float64)
        llrs[:, 0] = re * csi
        llrs[:, 1] = im * csi
        return llrs.ravel()
    if modulation == "16qam":
        vi = re * _SQRT10
        vq = im * _SQRT10
        llrs = np.empty((n, 4), dtype=np.float64)
        llrs[:, 0] = -vi * csi
        llrs[:, 1] = (np.abs(vi) - 2.0) * csi
        llrs[:, 2] = -vq * csi
        llrs[:, 3] = (np.abs(vq) - 2.0) * csi
        return llrs.ravel()
    if modulation == "64qam":
        vi = re * _SQRT42
        vq = im * _SQRT42
        llrs = np.empty((n, 6), dtype=np.float64)
        llrs[:, 0] = -vi * csi
        llrs[:, 1] = (np.abs(vi) - 4.0) * csi
        llrs[:, 2] = (np.abs(np.abs(vi) - 4.0) - 2.0) * csi
        llrs[:, 3] = -vq * csi
        llrs[:, 4] = (np.abs(vq) - 4.0) * csi
        llrs[:, 5] = (np.abs(np.abs(vq) - 4.0) - 2.0) * csi
        return llrs.ravel()
    raise ValueError(f"Unsupported OFDM modulation: {modulation}")


def _synthesize_ofdm_symbols(
    active_spectra: np.ndarray,
    ofdm: OfdmParams,
    tables: _OfdmTables,
    amplitude: float,
) -> np.ndarray:
    """Batch real-baseband IFFT, CFR soft-clip + filter, CP, and overlap-add."""
    n_syms = active_spectra.shape[0]
    n_fft = ofdm.fft_size
    n_cp = ofdm.cp_samples
    n_sym = ofdm.symbol_samples
    k_min, k_max = ofdm.active_bin_range

    full_spec = np.zeros((n_syms, n_fft // 2 + 1), dtype=np.complex128)
    full_spec[:, tables.active_bins] = active_spectra

    # Unit-RMS useful time-domain symbols
    u = np.fft.irfft(full_spec, n=n_fft, axis=1) * tables.ifft_norm

    # Crest-Factor Reduction (clip + out-of-band spectral zeroing)
    limit = ofdm.cfr_clip_sigma
    u_clip = np.clip(u, -limit, limit)
    spec_filt = np.fft.rfft(u_clip, axis=1)
    spec_filt[:, :k_min] = 0.0
    spec_filt[:, k_max + 1 :] = 0.0
    u = np.fft.irfft(spec_filt, n=n_fft, axis=1)

    # Overlap-add with cyclic prefix + raised-cosine edge taper (zero distortion in N_fft)
    w = ofdm.window_taper_samples
    out = np.zeros(n_syms * n_sym + w, dtype=np.float64)
    for m in range(n_syms):
        sym = u[m]
        start = m * n_sym
        cp = sym[-n_cp:].copy()
        if w > 0:
            cp[:w] *= tables.taper_up
            suffix = sym[:w] * tables.taper_down
            out[start : start + n_cp] += cp
            out[start + n_cp : start + n_sym] += sym
            out[start + n_sym : start + n_sym + w] += suffix
        else:
            out[start : start + n_cp] = cp
            out[start + n_cp : start + n_sym] = sym

    out *= amplitude * tables.tx_scale
    np.clip(out, -amplitude, amplitude, out=out)
    return out.astype(np.float32)


def modulate_ofdm_frame(
    header_bytes: bytes,
    body_bytes: bytes,
    profile: AudioProfile,
    amplitude: float = 0.8,
    *,
    include_lead_trail: bool = True,
) -> np.ndarray:
    """Modulate a Protocol v4 header (32 B, MRC QPSK) + body (QAM) OFDM frame."""
    if profile.phy != "ofdm" or profile.ofdm is None:
        raise ValueError(f"Profile '{profile.name}' is not an OFDM profile")
    if len(header_bytes) != OFDM_HEADER_LEN:
        raise ValueError(
            f"OFDM header must be {OFDM_HEADER_LEN} bytes, got {len(header_bytes)}"
        )

    ofdm = profile.ofdm
    tables = _get_ofdm_tables(ofdm)
    n_act = ofdm.num_active_bins
    n_data = ofdm.num_data_subcarriers

    # Body symbol count (accounts for optional K=5 inner convolutional code)
    n_body_syms = profile.symbols_for_bytes(len(body_bytes)) if body_bytes else 0
    total_syms = ofdm.training_symbols + 1 + n_body_syms
    spectra = np.zeros((total_syms, n_act), dtype=np.complex128)

    # 1. Antipodal BPSK training symbols (+X, -X, ...) to suppress coherent out-of-CP reverb
    for t_idx in range(ofdm.training_symbols):
        sign = 1.0 if (t_idx % 2 == 0) else -1.0
        spectra[t_idx] = sign * tables.train_freq

    # 2. QPSK header symbol (sym_idx = 0) with full frequency-diversity repetition
    hdr_bits = np.unpackbits(np.frombuffer(header_bytes, dtype=np.uint8))
    hdr_syms_128 = _bits_to_qam(hdr_bits, "qpsk")
    n_rep = n_data // _HEADER_QPSK_SYMS
    rem = n_data - n_rep * _HEADER_QPSK_SYMS
    if rem > 0:
        hdr_syms_full = np.concatenate((np.tile(hdr_syms_128, n_rep), hdr_syms_128[:rem]))
    else:
        hdr_syms_full = np.tile(hdr_syms_128, n_rep)

    prbs0 = tables.prbs_table[0]
    hdr_row = ofdm.training_symbols
    spectra[hdr_row, tables.pilot_rel_idx] = PILOT_AMPLITUDE * prbs0[tables.pilot_rel_idx]
    spectra[hdr_row, tables.data_rel_idx] = hdr_syms_full * prbs0[tables.data_rel_idx]

    # 3. QAM body symbols (sym_idx = 1 .. n_body_syms)
    if n_body_syms > 0:
        info_bits = np.unpackbits(np.frombuffer(body_bytes, dtype=np.uint8))
        if ofdm.conv_code_rate != "none":
            coded_bits = _conv_encode_bits(info_bits, ofdm.conv_code_rate)
            perm = _bit_interleave_perm(len(coded_bits))
            tx_payload_bits = coded_bits[perm]
        else:
            tx_payload_bits = info_bits

        total_slot_bits = n_body_syms * profile.bits_per_symbol
        pad_len = total_slot_bits - len(tx_payload_bits)
        if pad_len > 0:
            # Pad with deterministic PRBS bits (NOT 0x00) so trailing 64-QAM symbols stay unit-energy!
            tx_bits = np.concatenate((tx_payload_bits, tables.pad_bits_pool[:pad_len]))
        else:
            tx_bits = tx_payload_bits

        qam_syms = _bits_to_qam(tx_bits, profile.modulation).reshape(n_body_syms, n_data)

        sym_indices = np.arange(1, n_body_syms + 1) % _PRBS_PERIOD
        prbs_body = tables.prbs_table[sym_indices]
        body_start_row = ofdm.training_symbols + 1
        spectra[body_start_row:, tables.pilot_rel_idx] = (
            PILOT_AMPLITUDE * prbs_body[:, tables.pilot_rel_idx]
        )
        spectra[body_start_row:, tables.data_rel_idx] = (
            qam_syms * prbs_body[:, tables.data_rel_idx]
        )

    ofdm_wave = _synthesize_ofdm_symbols(spectra, ofdm, tables, amplitude)

    fs = profile.sample_rate
    chirp_wave = (amplitude * generate_chirp(profile)).astype(np.float32)
    chirp_guard = np.zeros(int(round(profile.chirp_guard_s * fs)), dtype=np.float32)

    parts: list[np.ndarray] = []
    if include_lead_trail and profile.lead_silence_s > 0:
        parts.append(
            np.zeros(int(round(profile.lead_silence_s * fs)), dtype=np.float32)
        )
    parts.extend([chirp_wave, chirp_guard, ofdm_wave])
    if include_lead_trail and profile.trail_silence_s > 0:
        parts.append(
            np.zeros(int(round(profile.trail_silence_s * fs)), dtype=np.float32)
        )
    return np.concatenate(parts)


def modulate_ofdm_raw_frame(
    frame_bytes: bytes,
    profile: AudioProfile,
    amplitude: float = 0.8,
    *,
    include_lead_trail: bool = True,
) -> np.ndarray:
    """Modulate concatenated `header (32 B) + body` bytes into an OFDM waveform."""
    if len(frame_bytes) < OFDM_HEADER_LEN:
        raise ValueError(
            f"OFDM frame must be at least {OFDM_HEADER_LEN} bytes, got {len(frame_bytes)}"
        )
    return modulate_ofdm_frame(
        frame_bytes[:OFDM_HEADER_LEN],
        frame_bytes[OFDM_HEADER_LEN:],
        profile,
        amplitude=amplitude,
        include_lead_trail=include_lead_trail,
    )


def _fit_linear_phase(
    z: np.ndarray,
    bins: np.ndarray,
    max_abs_slope: float,
) -> tuple[float, float]:
    """Fit phase(z) ~= intercept + slope * bins without 2*pi wrapping issues."""
    weights = np.abs(z)
    total_w = float(np.sum(weights))
    if total_w <= 1e-12:
        return 0.0, 0.0

    phi_mid = float(np.angle(np.sum(z)))
    z_rot = z * np.exp(-1j * phi_mid)
    angles = np.angle(z_rot)

    k = bins.astype(np.float64)
    k_mean = float(np.sum(weights * k) / total_w)
    dk = k - k_mean
    denom = float(np.sum(weights * dk * dk))

    if denom <= 1e-12:
        slope = 0.0
    else:
        raw_slope = float(np.sum(weights * dk * angles) / denom)
        slope = max(-max_abs_slope, min(max_abs_slope, raw_slope))

    da = float(np.sum(weights * (angles - slope * dk)) / total_w)
    intercept = phi_mid + da - slope * k_mean
    return intercept, slope


_SINC_OFFSETS = np.arange(-3, 5, dtype=np.float64)  # 8-tap windowed-sinc kernel


def _extract_symbol_window(
    x: np.ndarray,
    pos_int: int,
    n_fft: int,
    sfo_ppm: float,
) -> np.ndarray:
    """Extract an `n_fft`-sample window, applying windowed-sinc SFO resampling when needed."""
    if abs(sfo_ppm) < 15e-6:
        if pos_int < 0 or pos_int + n_fft > len(x):
            raise DSPError(
                f"OFDM audio buffer too short (need [{pos_int}:{pos_int + n_fft}], len={len(x)})"
            )
        return x[pos_int : pos_int + n_fft]

    t = pos_int + np.arange(n_fft, dtype=np.float64) * (1.0 + sfo_ppm)
    idx_base = np.floor(t).astype(np.int64)
    if idx_base[0] - 3 < 0 or idx_base[-1] + 4 >= len(x):
        raise DSPError(
            f"OFDM audio buffer too short for SFO resampling (len={len(x)})"
        )
    frac = t - idx_base  # [0, 1)
    # 8-tap Hann-windowed sinc interpolation (flat response up to >21 kHz)
    u = frac[:, None] - _SINC_OFFSETS[None, :]  # (n_fft, 8)
    win = 0.5 * (1.0 + np.cos(np.pi * u / 4.0))
    weights = np.sinc(u) * win
    weights /= np.sum(weights, axis=1, keepdims=True)
    tap_indices = idx_base[:, None] + _SINC_OFFSETS.astype(np.int64)[None, :]
    return np.sum(x[tap_indices] * weights, axis=1)


def _equalize_one_symbol(
    x: np.ndarray,
    state: OfdmFrameState,
    ofdm: OfdmParams,
    tables: _OfdmTables,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equalize one OFDM symbol at `state.pos_int`.

    Returns `(x_data_hat, y_data_descrambled, h_data)` where `x_data_hat = y_data_descrambled / h_data`.
    """
    n_fft = ofdm.fft_size
    n_sym = ofdm.symbol_samples

    pos = state.pos_int
    sfo_ppm = max(-5e-4, min(5e-4, state.sfo_rate / n_sym))
    seg = _extract_symbol_window(x, pos, n_fft, sfo_ppm)

    if state.pending_delta_int != 0:
        slip_rot = np.exp(
            1j * (2.0 * np.pi * tables.active_bins * state.pending_delta_int / n_fft)
        )
        H_ref = state.H_est * slip_rot
    else:
        H_ref = state.H_est

    y_fft = np.fft.rfft(seg)[tables.active_bins]

    prbs = tables.prbs_table[state.next_sym_idx % _PRBS_PERIOD]
    x_pilots = PILOT_AMPLITUDE * prbs[tables.pilot_rel_idx]
    h_p_meas = y_fft[tables.pilot_rel_idx] / x_pilots

    # Pilot-based CPE + SFO phase slope relative to H_ref (up to +/- 500 ppm)
    max_sfo_per_sym = 5e-4 * n_sym
    max_slope = (2.0 * np.pi / n_fft) * max_sfo_per_sym
    r_p = h_p_meas * np.conj(H_ref[tables.pilot_rel_idx])
    cpe, slope = _fit_linear_phase(r_p, tables.pilot_bins, max_abs_slope=max_slope)

    H_pred = H_ref * np.exp(1j * (cpe + slope * tables.active_bins))

    alpha = ofdm.pilot_smooth_alpha
    if alpha > 0.0:
        dh_p = h_p_meas - H_pred[tables.pilot_rel_idx]
        dh_re = np.interp(tables.active_bins, tables.pilot_bins, np.real(dh_p))
        dh_im = np.interp(tables.active_bins, tables.pilot_bins, np.imag(dh_p))
        H_cur = H_pred + alpha * (dh_re + 1j * dh_im)
    else:
        H_cur = H_pred

    h_data = H_cur[tables.data_rel_idx]
    y_data = y_fft[tables.data_rel_idx] * prbs[tables.data_rel_idx]
    safe_h = np.where(np.abs(h_data) > 1e-12, h_data, 1e-12 + 0j)
    x_data_hat = y_data / safe_h

    measured_sfo = -slope * n_fft / (2.0 * np.pi)
    state.sfo_rate = 0.7 * state.sfo_rate + 0.3 * measured_sfo
    state.accum_drift += measured_sfo

    if abs(state.accum_drift) >= 0.5:
        delta_int = int(round(state.accum_drift))
        state.accum_drift -= delta_int
    else:
        delta_int = 0

    state.H_est = H_cur
    state.pos_int = pos + n_sym + delta_int
    state.pending_delta_int = delta_int
    state.next_sym_idx += 1
    return x_data_hat, y_data, h_data


def ofdm_header_required_samples(profile: AudioProfile) -> int:
    """Minimum samples after `data_start_sample` needed to demodulate the OFDM header."""
    assert profile.ofdm is not None
    ofdm = profile.ofdm
    search_rad = min(ofdm.cp_samples // 2, 128)
    return (ofdm.training_symbols + 1) * ofdm.symbol_samples + search_rad + 64


def ofdm_body_required_samples(
    frame_state: OfdmFrameState,
    body_len: int,
    profile: AudioProfile,
) -> int:
    """Minimum buffer length (absolute index) needed to demodulate `body_len` bytes."""
    assert profile.ofdm is not None
    ofdm = profile.ofdm
    n_body_syms = profile.symbols_for_bytes(body_len) if body_len > 0 else 0
    if n_body_syms == 0:
        return frame_state.pos_int
    drift_margin = max(32, int(math.ceil(0.0003 * n_body_syms * ofdm.symbol_samples)) + 16)
    return (
        frame_state.pos_int
        + (n_body_syms - 1) * ofdm.symbol_samples
        + ofdm.fft_size
        + drift_margin
    )


def demodulate_ofdm_header(
    filtered_samples: np.ndarray,
    data_start_sample: int,
    profile: AudioProfile,
) -> tuple[bytes, OfdmFrameState]:
    """Perform fine timing sync, training channel estimation, and MRC QPSK header demod."""
    if profile.phy != "ofdm" or profile.ofdm is None:
        raise ValueError(f"Profile '{profile.name}' is not an OFDM profile")

    x = np.asarray(filtered_samples, dtype=np.float64)
    ofdm = profile.ofdm
    tables = _get_ofdm_tables(ofdm)
    n_fft = ofdm.fft_size
    n_cp = ofdm.cp_samples
    n_sym = ofdm.symbol_samples

    search_rad = min(n_cp // 2, 128)
    t0_nom = data_start_sample + n_cp
    win_lo = max(0, t0_nom - search_rad)

    min_needed = t0_nom + ofdm.training_symbols * n_sym + n_fft
    if len(x) < min_needed:
        raise DSPError(
            f"OFDM buffer too short for training+header (need {min_needed}, have {len(x)})"
        )

    # Fine timing sync: cross-correlate training region against known time-domain training sym
    rev_train = tables.train_time[::-1]
    seg0_hi = min(len(x), t0_nom + search_rad + n_fft)
    corr0 = np.abs(fftconvolve(x[win_lo:seg0_hi], rev_train, mode="valid"))

    t1_lo = win_lo + n_sym
    seg1_hi = min(len(x), t1_lo + len(corr0) + n_fft - 1)
    corr1 = np.abs(fftconvolve(x[t1_lo:seg1_hi], rev_train, mode="valid"))

    n_valid = min(len(corr0), len(corr1))
    if n_valid == 0:
        raise DSPError("OFDM fine timing search window empty")

    combined = corr0[:n_valid] + corr1[:n_valid]
    peak_rel = int(np.argmax(combined))
    peak_val = float(combined[peak_rel])

    # Leading-edge selection: lock to earliest strong direct path in reverberant rooms
    lookback = min(peak_rel, max(8, n_cp // 4))
    lead_rel = peak_rel
    if lookback > 0 and peak_val > 1e-12:
        thresh = 0.55 * peak_val
        earlier = np.flatnonzero(combined[peak_rel - lookback : peak_rel + 1] >= thresh)
        if earlier.size > 0:
            lead_rel = (peak_rel - lookback) + int(earlier[0])

    t0_peak = win_lo + lead_rel

    # Modest back-off into CP (~32 samples or 12% of CP) for pre-cursor filter ringing
    back_off = max(4, min(32, n_cp - ofdm.window_taper_samples - 4, int(round(0.12 * n_cp))))
    pos1 = max(0, t0_peak - back_off)
    pos2 = pos1 + n_sym

    if pos2 + n_fft > len(x):
        raise DSPError("OFDM buffer too short after fine timing lock")

    y1 = np.fft.rfft(x[pos1 : pos1 + n_fft])[tables.active_bins]
    # Training symbol 1 is antipodal (-X_train), so negate y2 to align sign with y1
    y2 = -np.fft.rfft(x[pos2 : pos2 + n_fft])[tables.active_bins]

    # Estimate initial CFO & SFO between training symbols 0 and 1
    max_sfo_per_sym = 5e-4 * n_sym
    max_slope = (2.0 * np.pi / n_fft) * max_sfo_per_sym
    z_train = y2 * np.conj(y1)
    a0, b0 = _fit_linear_phase(z_train, tables.active_bins, max_abs_slope=max_slope)
    init_sfo = -b0 * n_fft / (2.0 * np.pi)
    init_sfo_ppm = max(-5e-4, min(5e-4, init_sfo / n_sym))

    # Re-extract training symbols with SFO resampling when clock offset is significant
    # so H_init is completely free of intra-symbol ICI on 64-QAM high-frequency bins.
    if abs(init_sfo_ppm) >= 15e-6 and pos1 >= 4 and pos2 + n_fft + 8 < len(x):
        y1 = np.fft.rfft(_extract_symbol_window(x, pos1, n_fft, init_sfo_ppm))[
            tables.active_bins
        ]
        y2 = -np.fft.rfft(_extract_symbol_window(x, pos2, n_fft, init_sfo_ppm))[
            tables.active_bins
        ]
        z_train = y2 * np.conj(y1)
        a0, b0 = _fit_linear_phase(z_train, tables.active_bins, max_abs_slope=max_slope)
        init_sfo = -b0 * n_fft / (2.0 * np.pi)

    # Coherently combine both antipodal training symbols aligned to `pos2`
    y1_to_2 = y1 * np.exp(1j * (a0 + b0 * tables.active_bins))
    H_init = 0.5 * (y1_to_2 + y2) / tables.train_freq

    state = OfdmFrameState(
        pos_int=pos1 + ofdm.training_symbols * n_sym,
        pending_delta_int=0,
        H_est=H_init,
        accum_drift=0.0,
        sfo_rate=init_sfo,
        next_sym_idx=0,
    )

    # Demodulate QPSK header symbol (sym_idx = 0) with Maximal Ratio Combining (MRC)
    _, y_hdr, h_hdr = _equalize_one_symbol(x, state, ofdm, tables)
    n_data = ofdm.num_data_subcarriers
    n_rep = n_data // _HEADER_QPSK_SYMS
    num = np.zeros(_HEADER_QPSK_SYMS, dtype=np.complex128)
    den = np.zeros(_HEADER_QPSK_SYMS, dtype=np.float64)
    for r in range(n_rep):
        sl = slice(r * _HEADER_QPSK_SYMS, (r + 1) * _HEADER_QPSK_SYMS)
        num += np.conj(h_hdr[sl]) * y_hdr[sl]
        den += np.abs(h_hdr[sl]) ** 2
    rem = n_data - n_rep * _HEADER_QPSK_SYMS
    if rem > 0:
        sl_tail = slice(n_rep * _HEADER_QPSK_SYMS, n_data)
        num[:rem] += np.conj(h_hdr[sl_tail]) * y_hdr[sl_tail]
        den[:rem] += np.abs(h_hdr[sl_tail]) ** 2

    hdr_mrc = num / np.maximum(den, 1e-12)
    hdr_bits = _qam_to_bits(hdr_mrc, "qpsk")
    header_bytes = np.packbits(hdr_bits[: OFDM_HEADER_LEN * 8]).tobytes()
    return header_bytes, state


def demodulate_ofdm_body(
    filtered_samples: np.ndarray,
    frame_state: OfdmFrameState,
    body_len: int,
    profile: AudioProfile,
) -> tuple[bytes, int]:
    """Demodulate `body_len` bytes using the active `OfdmFrameState`."""
    if profile.phy != "ofdm" or profile.ofdm is None:
        raise ValueError(f"Profile '{profile.name}' is not an OFDM profile")

    if body_len <= 0:
        return b"", frame_state.pos_int

    x = np.asarray(filtered_samples, dtype=np.float64)
    ofdm = profile.ofdm
    tables = _get_ofdm_tables(ofdm)

    n_body_syms = profile.symbols_for_bytes(body_len)
    n_data = ofdm.num_data_subcarriers
    eq_syms = np.empty((n_body_syms, n_data), dtype=np.complex128)
    csi_mat = np.empty((n_body_syms, n_data), dtype=np.float64)

    for i in range(n_body_syms):
        eq_i, _, h_i = _equalize_one_symbol(x, frame_state, ofdm, tables)
        eq_syms[i] = eq_i
        csi_mat[i] = np.abs(h_i) ** 2

    if ofdm.conv_code_rate != "none":
        info_bits_len = body_len * 8
        coded_bits_len = ofdm.coded_bit_count(info_bits_len)
        csi_flat = csi_mat.ravel()
        mean_csi = float(np.mean(csi_flat))
        if mean_csi > 1e-12:
            csi_flat = csi_flat / mean_csi
        llrs_interleaved = _qam_to_soft_llrs(
            eq_syms.ravel(), csi_flat, profile.modulation
        )[:coded_bits_len]
        perm = _bit_interleave_perm(coded_bits_len)
        llrs = np.empty_like(llrs_interleaved)
        llrs[perm] = llrs_interleaved
        dec_bits = _viterbi_decode_soft(llrs, info_bits_len, ofdm.conv_code_rate)
        return np.packbits(dec_bits)[:body_len].tobytes(), frame_state.pos_int

    bits = _qam_to_bits(eq_syms.ravel(), profile.modulation)
    raw_bytes = np.packbits(bits)[:body_len].tobytes()
    return raw_bytes, frame_state.pos_int
