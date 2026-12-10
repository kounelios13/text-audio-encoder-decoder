"""Physical-layer DSP: bandpass filter, chirp sync, and dual-tone FSK mod/demod."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import butter, chirp, fftconvolve, hilbert, sosfilt

from .framing import (
    HEADER_ENCODED_LEN,
    DecodedMessage,
    FramingError,
    TransferAssembler,
    decode_chunk_body,
    decode_header,
)
from .profiles import AudioProfile

LEAD_SILENCE_S = 0.10
TRAIL_SILENCE_S = 0.10
INTER_CHUNK_SILENCE_S = 0.30


class DSPError(Exception):
    """Raised when acoustic synchronization or demodulation fails."""


@dataclass(frozen=True)
class SyncResult:
    """Metadata for a detected synchronization chirp."""

    chirp_start_sample: int
    data_start_sample: int
    correlation_score: float
    snr_db: float


def design_bandpass(profile: AudioProfile, order: int = 4) -> np.ndarray:
    """Design a Butterworth bandpass filter (SOS form) for the profile."""
    low_hz, high_hz = profile.bandpass_hz
    return butter(
        order,
        [low_hz, high_hz],
        btype="bandpass",
        fs=profile.sample_rate,
        output="sos",
    )


def apply_bandpass(samples: np.ndarray, profile: AudioProfile) -> np.ndarray:
    """Remove DC offset and apply the profile's causal Butterworth bandpass filter."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)
    arr = arr - np.mean(arr)
    sos = design_bandpass(profile)
    filtered = sosfilt(sos, arr)
    return filtered.astype(np.float32)


def _fade_envelope(length: int, fade_samples: int) -> np.ndarray:
    """Linear fade-in / fade-out envelope."""
    env = np.ones(length, dtype=np.float64)
    fade = min(fade_samples, length // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, endpoint=False)
        env[:fade] = ramp
        env[-fade:] = ramp[::-1]
    return env


def generate_chirp(profile: AudioProfile) -> np.ndarray:
    """Generate a unit-peak Linear FM up-chirp template for the profile."""
    fs = profile.sample_rate
    n_samples = int(round(profile.chirp_duration_s * fs))
    t = np.arange(n_samples, dtype=np.float64) / fs
    f0, f1 = profile.chirp_hz
    wave = chirp(t, f0=f0, f1=f1, t1=profile.chirp_duration_s, method="linear")
    fade_samples = int(round(profile.fade_duration_s * fs))
    wave *= _fade_envelope(n_samples, fade_samples)
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave /= peak
    return wave.astype(np.float32)


def detect_chirp(
    filtered_samples: np.ndarray,
    profile: AudioProfile,
    threshold: float = 0.16,
    min_snr_db: float = 11.0,
    find_first: bool = False,
) -> SyncResult | None:
    """Locate the synchronization chirp using normalized FFT matched filtering.

    Uses the analytic envelope (Hilbert transform) of the cross-correlation so
    detection is invariant to carrier phase shifts, polarity inversion, and
    fractional-sample delays. When `find_first=True`, locks onto the earliest
    chirp in the buffer (needed for multi-chunk offline buffers).
    """
    x = np.asarray(filtered_samples, dtype=np.float64)
    template = generate_chirp(profile).astype(np.float64)
    chirp_len = len(template)

    if len(x) < chirp_len:
        return None

    template_norm = np.linalg.norm(template)
    if template_norm == 0:
        return None
    template_unit = template / template_norm

    corr = fftconvolve(x, template_unit[::-1], mode="valid")
    env = np.abs(hilbert(corr))

    # Sliding window L2 norm of x for gain/AGC-invariant normalization
    sq = x * x
    csum = np.empty(len(sq) + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    window_energy = csum[chirp_len:] - csum[:-chirp_len]
    max_energy = float(np.max(window_energy)) if window_energy.size else 0.0
    if max_energy <= 1e-10:
        return None
    # Ignore near-silent windows (< 1% of peak energy) so Hilbert tails from a
    # nearby chirp cannot blow up env / local_norm over digital silence.
    valid_mask = window_energy > max(1e-10, 0.01 * max_energy)
    local_norm = np.sqrt(np.maximum(window_energy, 1e-12))

    norm_env = np.zeros_like(env)
    norm_env[valid_mask] = env[valid_mask] / local_norm[valid_mask]

    if find_first:
        above = np.flatnonzero(norm_env >= threshold)
        if above.size == 0:
            return None
        first_idx = int(above[0])
        win_end = min(len(norm_env), first_idx + chirp_len)
        peak_idx = first_idx + int(np.argmax(norm_env[first_idx:win_end]))
    else:
        peak_idx = int(np.argmax(norm_env))

    peak_val = float(norm_env[peak_idx])
    if peak_val < threshold:
        return None

    median_floor = float(np.median(norm_env[valid_mask])) if np.any(valid_mask) else 1e-6
    snr_db = 20.0 * math.log10(peak_val / max(median_floor, 1e-6))
    if snr_db < min_snr_db:
        return None

    guard_samples = int(round(profile.chirp_guard_s * profile.sample_rate))
    data_start = peak_idx + chirp_len + guard_samples

    return SyncResult(
        chirp_start_sample=peak_idx,
        data_start_sample=data_start,
        correlation_score=min(peak_val, 1.0),
        snr_db=snr_db,
    )


def bytes_to_symbols(data: bytes, bits_per_symbol: int) -> np.ndarray:
    """Convert bytes to MSB-first symbol indices (0..2^k - 1)."""
    if bits_per_symbol == 1:
        shifts = (7, 6, 5, 4, 3, 2, 1, 0)
        mask = 0x01
    elif bits_per_symbol == 2:
        shifts = (6, 4, 2, 0)
        mask = 0x03
    else:
        raise ValueError(f"Unsupported bits_per_symbol: {bits_per_symbol}")

    raw = np.frombuffer(data, dtype=np.uint8)
    out = np.empty(len(raw) * len(shifts), dtype=np.uint8)
    for idx, shift in enumerate(shifts):
        out[idx :: len(shifts)] = (raw >> shift) & mask
    return out


def symbols_to_bytes(symbols: np.ndarray, bits_per_symbol: int) -> bytes:
    """Convert MSB-first symbol indices back to bytes."""
    syms_per_byte = 8 // bits_per_symbol
    if len(symbols) % syms_per_byte != 0:
        raise ValueError(
            f"Symbol count ({len(symbols)}) not divisible by {syms_per_byte}"
        )

    reshaped = np.asarray(symbols, dtype=np.uint8).reshape(-1, syms_per_byte)
    acc = np.zeros(len(reshaped), dtype=np.uint8)
    for col in range(syms_per_byte):
        acc = (acc << bits_per_symbol) | reshaped[:, col]
    return acc.tobytes()


def _bytes_to_mfsk_indices(data: bytes, profile: AudioProfile) -> np.ndarray:
    """Pack bytes into a 2D array `(n_symbols, num_subbands)` of tone indices."""
    num_subbands = len(profile.frequencies)
    bits_per_band = profile.bits_per_subband
    bytes_per_sym = profile.bits_per_symbol // 8
    n_syms = profile.symbols_for_bytes(len(data))
    if n_syms == 0:
        return np.empty((0, num_subbands), dtype=np.uint8)

    padded_len = n_syms * bytes_per_sym
    if len(data) < padded_len:
        raw = np.frombuffer(data + b"\x00" * (padded_len - len(data)), dtype=np.uint8)
    else:
        raw = np.frombuffer(data, dtype=np.uint8)

    if bits_per_band == 4:
        # Fast vectorized nibble unpacking: 2 sub-bands per byte
        nibbles = np.empty(len(raw) * 2, dtype=np.uint8)
        nibbles[0::2] = (raw >> 4) & 0x0F
        nibbles[1::2] = raw & 0x0F
        return nibbles.reshape(n_syms, num_subbands)

    # Generic fallback for other power-of-2 sub-band sizes
    bits = np.unpackbits(raw).reshape(n_syms, num_subbands, bits_per_band)
    weights = (1 << np.arange(bits_per_band - 1, -1, -1, dtype=np.uint16))
    return np.sum(bits.astype(np.uint16) * weights, axis=2).astype(np.uint8)


def _mfsk_indices_to_bytes(
    indices: np.ndarray, byte_count: int, profile: AudioProfile
) -> bytes:
    """Unpack `(n_symbols, num_subbands)` tone indices back to `byte_count` bytes."""
    bits_per_band = profile.bits_per_subband
    if bits_per_band == 4:
        flat = np.asarray(indices, dtype=np.uint8).ravel()
        packed = (flat[0::2] << 4) | (flat[1::2] & 0x0F)
        return packed[:byte_count].tobytes()

    flat = np.asarray(indices, dtype=np.uint8).ravel()
    bit_cols = [((flat >> shift) & 1) for shift in range(bits_per_band - 1, -1, -1)]
    bits = np.stack(bit_cols, axis=1).ravel()
    return np.packbits(bits)[:byte_count].tobytes()


def modulate_frame(
    frame_bytes: bytes,
    profile: AudioProfile,
    amplitude: float = 0.8,
) -> np.ndarray:
    """Modulate frame bytes into a float32 audio waveform with sync chirp."""
    if profile.phy == "ofdm":
        from .ofdm import modulate_ofdm_raw_frame

        return modulate_ofdm_raw_frame(frame_bytes, profile, amplitude=amplitude)

    fs = profile.sample_rate
    lead_samples = int(round(profile.lead_silence_s * fs))
    trail_samples = int(round(profile.trail_silence_s * fs))
    chirp_guard_samples = int(round(profile.chirp_guard_s * fs))

    sym_samples = int(round(profile.symbol_duration_s * fs))
    guard_samples = int(round(profile.guard_duration_s * fs))
    fade_samples = int(round(profile.fade_duration_s * fs))
    slot_samples = sym_samples + guard_samples

    t = np.arange(sym_samples, dtype=np.float64) / fs
    env = _fade_envelope(sym_samples, fade_samples)
    chirp_wave = (amplitude * generate_chirp(profile)).astype(np.float32)

    parts = [
        np.zeros(lead_samples, dtype=np.float32),
        chirp_wave,
        np.zeros(chirp_guard_samples, dtype=np.float32),
    ]

    if profile.modulation == "mfsk":
        sym_indices = _bytes_to_mfsk_indices(frame_bytes, profile)
        n_syms, num_subbands = sym_indices.shape
        if n_syms > 0:
            # Precompute unit-amplitude windowed tones per (subband, tone_idx)
            # with deterministic Schroeder phases to minimize crest factor (PAPR)
            tones_per_band = len(profile.frequencies[0])
            tone_bank = np.empty(
                (num_subbands, tones_per_band, sym_samples), dtype=np.float64
            )
            for b_idx, band_freqs in enumerate(profile.frequencies):
                phase = math.pi * b_idx * (b_idx + 1) / max(1, num_subbands)
                for t_idx, freq in enumerate(band_freqs):
                    tone_bank[b_idx, t_idx] = env * np.sin(
                        2.0 * np.pi * freq * t + phase
                    )

            # Vectorized synthesis across all symbols
            out = np.zeros((n_syms, slot_samples), dtype=np.float32)
            band_ids = np.arange(num_subbands)
            for s_idx in range(n_syms):
                composite = np.sum(tone_bank[band_ids, sym_indices[s_idx]], axis=0)
                peak = float(np.max(np.abs(composite)))
                scale = (amplitude / peak) if peak > 1e-9 else 0.0
                out[s_idx, :sym_samples] = (composite * scale).astype(np.float32)
            parts.append(out.ravel())
    else:
        # Precompute one multi-tone waveform per symbol index (2-FSK / 4-FSK)
        tone_table = []
        for tone_group in profile.frequencies:
            tone = np.zeros(slot_samples, dtype=np.float32)
            composite = sum(np.sin(2.0 * np.pi * f * t) for f in tone_group) / len(tone_group)
            tone[:sym_samples] = (amplitude * env * composite).astype(np.float32)
            tone_table.append(tone)

        symbols = bytes_to_symbols(frame_bytes, profile.bits_per_symbol)
        if len(symbols) > 0:
            sym_waves = np.concatenate([tone_table[int(s)] for s in symbols])
            parts.append(sym_waves)

    parts.append(np.zeros(trail_samples, dtype=np.float32))
    return np.concatenate(parts)


def modulate_transfer(
    chunks: list[bytes],
    profile: AudioProfile,
    amplitude: float = 0.8,
    repeat: int = 1,
) -> np.ndarray:
    """Modulate one or more v3/v4 chunks into a waveform with inter-chunk gaps."""
    if not chunks:
        raise ValueError("chunks must not be empty")
    if repeat < 1:
        raise ValueError("repeat must be >= 1")

    gap_s = (
        profile.ofdm.inter_frame_gap_s
        if profile.phy == "ofdm" and profile.ofdm is not None
        else profile.inter_chunk_silence_s
    )
    gap = np.zeros(int(round(gap_s * profile.sample_rate)), dtype=np.float32)
    chunk_waves = [modulate_frame(c, profile, amplitude=amplitude) for c in chunks]

    parts: list[np.ndarray] = []
    for rep in range(repeat):
        for idx, wave in enumerate(chunk_waves):
            if parts:
                parts.append(gap)
            parts.append(wave)
    return np.concatenate(parts)


def _demodulate_mfsk_bytes_with_pos(
    x: np.ndarray,
    start_sample: int,
    byte_count: int,
    profile: AudioProfile,
) -> tuple[bytes, int]:
    """Demodulate `byte_count` bytes for parallel multi-tone MFSK profiles."""
    fs = profile.sample_rate
    sym_samples = int(round(profile.symbol_duration_s * fs))
    guard_samples = int(round(profile.guard_duration_s * fs))
    slot_samples = sym_samples + guard_samples

    total_symbols = profile.symbols_for_bytes(byte_count)
    if total_symbols == 0:
        return b"", start_sample

    # Use exact orthogonal DFT window length when freq_spacing_hz is specified
    if profile.freq_spacing_hz and profile.freq_spacing_hz > 0:
        exact_win = int(round(fs / profile.freq_spacing_hz))
        if 0 < exact_win <= sym_samples:
            win_len = exact_win
            slack = sym_samples - win_len
            # Skip more of the leading edge (reverb tail) than trailing edge
            trim_start = int(round(0.68 * slack))
            window = np.ones(win_len, dtype=np.float64)
        else:
            trim_start = int(round(0.15 * sym_samples))
            trim_end = int(round(0.05 * sym_samples))
            win_len = max(1, sym_samples - trim_start - trim_end)
            window = np.hanning(win_len)
    else:
        trim_start = int(round(0.15 * sym_samples))
        trim_end = int(round(0.05 * sym_samples))
        win_len = max(1, sym_samples - trim_start - trim_end)
        window = np.hanning(win_len)

    t = np.arange(win_len, dtype=np.float64) / fs
    num_subbands = len(profile.frequencies)
    tones_per_band = len(profile.frequencies[0])

    flat_freqs = [f for band in profile.frequencies for f in band]
    ref_matrix = np.exp(-1j * 2.0 * np.pi * np.outer(flat_freqs, t)) * window[None, :]

    def _band_energies(segment: np.ndarray) -> np.ndarray:
        tone_e = np.abs(ref_matrix @ segment) ** 2
        return tone_e.reshape(num_subbands, tones_per_band)

    # Candidate timing offsets for clock-drift tracking (±2 ms, ±1 ms, 0)
    step_1ms = max(1, int(round(0.001 * fs)))
    candidate_offsets = (-2 * step_1ms, -step_1ms, 0, step_1ms, 2 * step_1ms)
    track_interval = 16
    track_lookahead = 8

    decoded_indices = np.empty((total_symbols, num_subbands), dtype=np.uint8)
    pos = start_sample

    for i in range(total_symbols):
        if i > 0 and i % track_interval == 0:
            lookahead = min(track_lookahead, total_symbols - i)
            best_offset = 0
            best_score = -1.0
            for offset in candidate_offsets:
                score = 0.0
                valid = True
                for k in range(lookahead):
                    s_idx = pos + offset + k * slot_samples + trim_start
                    e_idx = s_idx + win_len
                    if s_idx < 0 or e_idx > len(x):
                        valid = False
                        break
                    be = _band_energies(x[s_idx:e_idx])
                    sums = np.sum(be, axis=1)
                    maxs = np.max(be, axis=1)
                    mask = sums > 1e-12
                    if np.any(mask):
                        score += float(np.sum(maxs[mask] / sums[mask]))
                if valid and score > best_score:
                    best_score = score
                    best_offset = offset
            nudge = max(-step_1ms, min(step_1ms, best_offset))
            pos += nudge

        s_idx = pos + trim_start
        e_idx = s_idx + win_len
        if s_idx < 0 or e_idx > len(x):
            raise DSPError(
                f"Audio buffer too short while demodulating symbol {i}/{total_symbols} "
                f"(need sample {e_idx}, have {len(x)})"
            )

        be = _band_energies(x[s_idx:e_idx])
        decoded_indices[i] = np.argmax(be, axis=1).astype(np.uint8)
        pos += slot_samples

    return _mfsk_indices_to_bytes(decoded_indices, byte_count, profile), pos


def _demodulate_bytes_with_pos(
    filtered_samples: np.ndarray,
    start_sample: int,
    byte_count: int,
    profile: AudioProfile,
) -> tuple[bytes, int]:
    """Demodulate `byte_count` bytes with diversity combining and clock-drift tracking."""
    x = np.asarray(filtered_samples, dtype=np.float64)
    if profile.modulation == "mfsk":
        return _demodulate_mfsk_bytes_with_pos(x, start_sample, byte_count, profile)

    fs = profile.sample_rate
    sym_samples = int(round(profile.symbol_duration_s * fs))
    guard_samples = int(round(profile.guard_duration_s * fs))
    slot_samples = sym_samples + guard_samples

    syms_per_byte = 8 // profile.bits_per_symbol
    total_symbols = byte_count * syms_per_byte
    if total_symbols == 0:
        return b"", start_sample

    # Trim leading edge more aggressively to skip previous symbol's reverb tail
    trim_start = int(round(0.15 * sym_samples))
    trim_end = int(round(0.05 * sym_samples))
    win_len = sym_samples - trim_start - trim_end
    if win_len <= 0:
        trim_start = 0
        win_len = sym_samples

    t = np.arange(win_len, dtype=np.float64) / fs
    window = np.hanning(win_len)

    # Flatten all tone references into one matrix and map back to symbol indices
    flat_refs = []
    sym_slices = []
    offset_idx = 0
    for tone_group in profile.frequencies:
        for f in tone_group:
            flat_refs.append(window * np.exp(-1j * 2.0 * np.pi * f * t))
        sym_slices.append((offset_idx, offset_idx + len(tone_group)))
        offset_idx += len(tone_group)
    ref_matrix = np.array(flat_refs, dtype=np.complex128)
    n_syms = len(profile.frequencies)

    def _symbol_energies(segment: np.ndarray) -> np.ndarray:
        tone_e = np.abs(ref_matrix @ segment) ** 2
        out_e = np.empty(n_syms, dtype=np.float64)
        for s_i, (a, b) in enumerate(sym_slices):
            out_e[s_i] = np.sum(tone_e[a:b])
        return out_e

    # Candidate timing offsets for clock-drift tracking (±2 ms, ±1 ms, 0)
    step_1ms = max(1, int(round(0.001 * fs)))
    candidate_offsets = (-2 * step_1ms, -step_1ms, 0, step_1ms, 2 * step_1ms)
    track_interval = 16
    track_lookahead = 8

    symbols = np.empty(total_symbols, dtype=np.uint8)
    pos = start_sample

    for i in range(total_symbols):
        if i > 0 and i % track_interval == 0:
            lookahead = min(track_lookahead, total_symbols - i)
            best_offset = 0
            best_score = -1.0
            for offset in candidate_offsets:
                score = 0.0
                valid = True
                for k in range(lookahead):
                    s_idx = pos + offset + k * slot_samples + trim_start
                    e_idx = s_idx + win_len
                    if s_idx < 0 or e_idx > len(x):
                        valid = False
                        break
                    energies = _symbol_energies(x[s_idx:e_idx])
                    total_e = float(np.sum(energies))
                    if total_e > 1e-12:
                        score += float(np.max(energies)) / total_e
                if valid and score > best_score:
                    best_score = score
                    best_offset = offset
            nudge = max(-step_1ms, min(step_1ms, best_offset))
            pos += nudge

        s_idx = pos + trim_start
        e_idx = s_idx + win_len
        if s_idx < 0 or e_idx > len(x):
            raise DSPError(
                f"Audio buffer too short while demodulating symbol {i}/{total_symbols} "
                f"(need sample {e_idx}, have {len(x)})"
            )

        energies = _symbol_energies(x[s_idx:e_idx])
        symbols[i] = int(np.argmax(energies))
        pos += slot_samples

    return symbols_to_bytes(symbols, profile.bits_per_symbol), pos


def demodulate_bytes(
    filtered_samples: np.ndarray,
    start_sample: int,
    byte_count: int,
    profile: AudioProfile,
) -> bytes:
    """Demodulate `byte_count` bytes starting at `start_sample`."""
    data, _ = _demodulate_bytes_with_pos(
        filtered_samples, start_sample, byte_count, profile
    )
    return data


def decode_audio_buffer(
    samples: np.ndarray,
    profile: AudioProfile,
    passphrase: str | None = None,
    sync_threshold: float = 0.16,
) -> tuple[DecodedMessage, SyncResult]:
    """End-to-end offline decode of a 1-chunk or multi-chunk audio buffer."""
    if profile.phy == "ofdm":
        from .audio_io import StreamingReceiver
        from .crypto import DecryptionError

        rx = StreamingReceiver(
            profile=profile,
            passphrase=passphrase,
            sync_threshold=sync_threshold,
        )
        first_sync: SyncResult | None = None
        last_err: Exception | None = None
        step = max(4096, int(round(2.0 * profile.sample_rate)))
        arr = np.asarray(samples, dtype=np.float32)
        for start in range(0, len(arr), step):
            for ev in rx.feed(arr[start : start + step]):
                if ev.kind == "sync" and ev.sync is not None and first_sync is None:
                    first_sync = ev.sync
                elif ev.kind == "message" and ev.message is not None:
                    return ev.message, (first_sync or ev.sync)
                elif ev.kind == "error" and ev.error:
                    if "passphrase" in ev.error.lower() or "decryption" in ev.error.lower():
                        last_err = DecryptionError(ev.error)
                    else:
                        last_err = FramingError(ev.error)
        for ev in rx.flush():
            if ev.kind == "sync" and ev.sync is not None and first_sync is None:
                first_sync = ev.sync
            elif ev.kind == "message" and ev.message is not None:
                return ev.message, (first_sync or ev.sync)
            elif ev.kind == "error" and ev.error:
                if "passphrase" in ev.error.lower() or "decryption" in ev.error.lower():
                    last_err = DecryptionError(ev.error)
                else:
                    last_err = FramingError(ev.error)
        if first_sync is None:
            raise DSPError("Synchronization chirp not detected")
        if last_err is not None:
            raise last_err
        raise DSPError("Incomplete multi-chunk transfer in audio buffer")

    filtered = apply_bandpass(samples, profile)
    assembler = TransferAssembler(profile, passphrase=passphrase)

    fs = profile.sample_rate
    chirp_samples = int(round(profile.chirp_duration_s * fs))
    slot_samples = int(round(profile.total_symbol_duration_s * fs))

    offset = 0
    first_sync: SyncResult | None = None
    last_error: Exception | None = None

    while offset + chirp_samples <= len(filtered):
        sub = filtered[offset:]
        sync = detect_chirp(sub, profile, threshold=sync_threshold, find_first=True)
        if sync is None:
            break

        abs_sync = SyncResult(
            chirp_start_sample=offset + sync.chirp_start_sample,
            data_start_sample=offset + sync.data_start_sample,
            correlation_score=sync.correlation_score,
            snr_db=sync.snr_db,
        )
        if first_sync is None:
            first_sync = abs_sync

        try:
            header_bytes, body_start = _demodulate_bytes_with_pos(
                filtered, abs_sync.data_start_sample, HEADER_ENCODED_LEN, profile
            )
            header = decode_header(header_bytes)
        except (DSPError, FramingError) as exc:
            last_error = exc
            offset = abs_sync.chirp_start_sample + chirp_samples
            continue

        body_end = body_start + profile.symbols_for_bytes(header.body_len) * slot_samples
        try:
            body_bytes, tracked_end = _demodulate_bytes_with_pos(
                filtered, body_start, header.body_len, profile
            )
            body_end = tracked_end
            chunk_plain, body_errors = decode_chunk_body(body_bytes, header, profile)
            _, message = assembler.add_chunk(
                header, chunk_plain, body_errors_corrected=body_errors
            )
        except (DSPError, FramingError) as exc:
            last_error = exc
            offset = max(abs_sync.chirp_start_sample + chirp_samples, body_end)
            continue

        if message is not None:
            return message, first_sync

        offset = max(abs_sync.chirp_start_sample + chirp_samples, body_end)

    if first_sync is None:
        raise DSPError("Synchronization chirp not detected")
    if last_error is not None:
        raise last_error
    raise DSPError("Incomplete multi-chunk transfer in audio buffer")
