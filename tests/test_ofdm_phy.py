"""Physical-layer OFDM tests: clean loopback, AWGN, ±100 ppm drift, 3D room sims (Milestone 9A)."""

from __future__ import annotations

import numpy as np
import pytest
from reedsolo import RSCodec
from scipy.signal import butter, resample, sosfilt

from acoustic_modem.dsp import apply_bandpass, detect_chirp, modulate_frame
from acoustic_modem.framing import (
    _rs_decode_balanced,
    _rs_encode_balanced,
    deinterleave,
    interleave,
)
from acoustic_modem.ofdm import (
    OFDM_HEADER_LEN,
    _bits_to_qam,
    _qam_to_bits,
    demodulate_ofdm_body,
    demodulate_ofdm_header,
    modulate_ofdm_frame,
)
from acoustic_modem.profiles import AudioProfile, get_profile

OFDM_PROFILES = ["ofdm-air-robust", "ofdm-air-fast", "ofdm-cable"]


def _add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    active = signal[np.abs(signal) > 0.01]
    sig_power = float(np.mean(active**2)) if active.size else float(np.mean(signal**2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return (signal + noise).astype(np.float32)


def _add_pink_noise(
    signal: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=len(signal))
    freqs = np.fft.rfftfreq(len(signal))
    spectrum = np.fft.rfft(white)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spectrum * scale, n=len(signal))
    pink /= np.std(pink) + 1e-12
    active = signal[np.abs(signal) > 0.01]
    sig_power = float(np.mean(active**2)) if active.size else float(np.mean(signal**2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    return (signal + pink * np.sqrt(noise_power)).astype(np.float32)


def _encode_rs_packet(
    raw_payload: bytes, profile: AudioProfile, seed: int = 1
) -> tuple[bytes, bytes]:
    """Encode a 20-byte header + RS/interleaved body mimicking Protocol v4."""
    rng = np.random.default_rng(seed)
    raw_header = rng.integers(0, 256, size=20, dtype=np.uint8).tobytes()
    header_fec = bytes(RSCodec(12).encode(raw_header))
    assert len(header_fec) == OFDM_HEADER_LEN

    body_fec = _rs_encode_balanced(raw_payload, profile.rs_body_nsym)
    body_interleaved = interleave(body_fec, profile.interleave_depth)
    return header_fec, body_interleaved


def _decode_ofdm_rs_packet(
    audio: np.ndarray,
    profile: AudioProfile,
    expected_body_len: int,
) -> tuple[bytes, bytes, int, int]:
    """Run full OFDM RX chain (bandpass -> chirp -> header -> body -> deinterleave -> RS)."""
    filtered = apply_bandpass(audio, profile)
    sync = detect_chirp(filtered, profile, threshold=0.16, min_snr_db=10.0, find_first=True)
    assert sync is not None, "Synchronization chirp not detected"

    rx_hdr, frame_state = demodulate_ofdm_header(filtered, sync.data_start_sample, profile)
    hdr_dec, _, hdr_err = RSCodec(12).decode(rx_hdr)

    rx_body, _ = demodulate_ofdm_body(filtered, frame_state, expected_body_len, profile)
    deint = deinterleave(rx_body, profile.interleave_depth)
    plain, body_errs = _rs_decode_balanced(deint, profile.rs_body_nsym)
    return bytes(hdr_dec), plain, len(hdr_err), body_errs


# =========================================================
# 1. Constellation LUTs & Profile validation
# =========================================================


@pytest.mark.parametrize("mod,bps", [("qpsk", 2), ("16qam", 4), ("64qam", 6)])
def test_gray_qam_roundtrip_and_unit_energy(mod: str, bps: int):
    n_pts = 1 << bps
    # Test every single constellation symbol
    ints = np.arange(n_pts, dtype=np.uint8)
    bits = np.stack([(ints >> s) & 1 for s in range(bps - 1, -1, -1)], axis=1).ravel()
    syms = _bits_to_qam(bits, mod)
    mean_energy = float(np.mean(np.abs(syms) ** 2))
    assert abs(mean_energy - 1.0) < 1e-6

    recovered = _qam_to_bits(syms, mod)
    assert np.array_equal(recovered, bits)


def test_ofdm_profiles_specs():
    robust = get_profile("ofdm-air-robust")
    fast = get_profile("ofdm-air-fast")
    cable = get_profile("ofdm-cable")

    assert robust.phy == "ofdm" and robust.protocol_version == 4
    assert robust.bytes_per_ofdm_symbol == 203
    assert fast.bytes_per_ofdm_symbol == 539
    assert cable.bytes_per_ofdm_symbol == 273
    assert robust.max_transfer_bytes == 32 * 1024 * 1024
    assert cable.estimated_throughput_bps > fast.estimated_throughput_bps > robust.estimated_throughput_bps


# =========================================================
# 2. Clean Loopback & Header-Only Control Frames
# =========================================================


@pytest.mark.parametrize("profile_name", OFDM_PROFILES)
def test_ofdm_clean_loopback_zero_errors(profile_name: str):
    profile = get_profile(profile_name)
    rng = np.random.default_rng(1001)
    payload = rng.integers(0, 256, size=profile.chunk_payload_bytes, dtype=np.uint8).tobytes()
    header_fec, body_interleaved = _encode_rs_packet(payload, profile, seed=7)

    audio = modulate_ofdm_frame(header_fec, body_interleaved, profile, amplitude=0.8)
    assert audio.dtype == np.float32
    assert float(np.max(np.abs(audio))) <= 0.81

    # Also verify dsp.modulate_frame dispatches identically
    audio2 = modulate_frame(header_fec + body_interleaved, profile, amplitude=0.8)
    assert np.allclose(audio, audio2)

    # Prepend arbitrary silence offset + attenuation
    lead = np.zeros(int(0.37 * profile.sample_rate), dtype=np.float32)
    rx_audio = np.concatenate([lead, audio * 0.25])

    filtered = apply_bandpass(rx_audio, profile)
    sync = detect_chirp(filtered, profile, find_first=True)
    assert sync is not None
    rx_hdr, state = demodulate_ofdm_header(filtered, sync.data_start_sample, profile)
    rx_body, _ = demodulate_ofdm_body(filtered, state, len(body_interleaved), profile)

    # Strictly zero raw byte errors before FEC!
    assert rx_hdr == header_fec
    assert rx_body == body_interleaved


@pytest.mark.parametrize("profile_name", OFDM_PROFILES)
def test_ofdm_header_only_control_frame(profile_name: str):
    profile = get_profile(profile_name)
    raw_hdr = bytes(range(20))
    header_fec = bytes(RSCodec(12).encode(raw_hdr))
    audio = modulate_ofdm_frame(header_fec, b"", profile, amplitude=0.8)

    filtered = apply_bandpass(audio, profile)
    sync = detect_chirp(filtered, profile, find_first=True)
    assert sync is not None
    rx_hdr, _ = demodulate_ofdm_header(filtered, sync.data_start_sample, profile)
    assert rx_hdr == header_fec


# =========================================================
# 3. False Positive Rejection (5 s Silence & Pure Noise)
# =========================================================


@pytest.mark.parametrize("profile_name", OFDM_PROFILES)
def test_ofdm_zero_false_positives(profile_name: str):
    profile = get_profile(profile_name)
    rng = np.random.default_rng(42)

    silence = np.zeros(5 * profile.sample_rate, dtype=np.float32)
    assert detect_chirp(apply_bandpass(silence, profile), profile) is None

    noise = rng.normal(0.0, 0.2, size=5 * profile.sample_rate).astype(np.float32)
    assert detect_chirp(apply_bandpass(noise, profile), profile) is None


# =========================================================
# 4. Sampling Clock Offset (±100 ppm Drift)
# =========================================================


@pytest.mark.parametrize("profile_name", OFDM_PROFILES)
@pytest.mark.parametrize("ppm", [-100.0, 100.0])
def test_ofdm_clock_drift_100ppm(profile_name: str, ppm: float):
    profile = get_profile(profile_name)
    rng = np.random.default_rng(2026)
    payload = rng.integers(0, 256, size=profile.chunk_payload_bytes, dtype=np.uint8).tobytes()
    header_fec, body_interleaved = _encode_rs_packet(payload, profile, seed=19)

    audio = modulate_ofdm_frame(header_fec, body_interleaved, profile, amplitude=0.8)
    # Pad extra silence so resampled buffer has room
    pad = np.zeros(int(0.2 * profile.sample_rate), dtype=np.float32)
    audio_padded = np.concatenate([pad, audio, pad])

    new_len = int(round(len(audio_padded) * (1.0 + ppm * 1e-6)))
    drifted = resample(audio_padded.astype(np.float64), new_len).astype(np.float32)

    hdr_dec, plain, _, _ = _decode_ofdm_rs_packet(
        drifted, profile, len(body_interleaved)
    )
    assert hdr_dec == bytes(RSCodec(12).decode(header_fec)[0])
    assert plain == payload


# =========================================================
# 5. AWGN, Pink Noise & Soundcard Roll-Off
# =========================================================


def test_ofdm_air_robust_awgn_10db_and_pink():
    profile = get_profile("ofdm-air-robust")
    rng = np.random.default_rng(301)
    payload = rng.integers(0, 256, size=profile.chunk_payload_bytes, dtype=np.uint8).tobytes()
    header_fec, body_interleaved = _encode_rs_packet(payload, profile, seed=31)
    audio = modulate_ofdm_frame(header_fec, body_interleaved, profile, amplitude=0.8)

    noisy = _add_awgn(audio, snr_db=10.0, rng=rng)
    _, plain, _, _ = _decode_ofdm_rs_packet(noisy, profile, len(body_interleaved))
    assert plain == payload

    pink = _add_pink_noise(audio, snr_db=12.0, rng=rng)
    _, plain_p, _, _ = _decode_ofdm_rs_packet(pink, profile, len(body_interleaved))
    assert plain_p == payload


def test_ofdm_air_fast_awgn_18db():
    profile = get_profile("ofdm-air-fast")
    rng = np.random.default_rng(302)
    payload = rng.integers(0, 256, size=profile.chunk_payload_bytes, dtype=np.uint8).tobytes()
    header_fec, body_interleaved = _encode_rs_packet(payload, profile, seed=32)
    audio = modulate_ofdm_frame(header_fec, body_interleaved, profile, amplitude=0.8)

    noisy = _add_awgn(audio, snr_db=18.0, rng=rng)
    _, plain, _, _ = _decode_ofdm_rs_packet(noisy, profile, len(body_interleaved))
    assert plain == payload


def test_ofdm_cable_awgn_28db_with_soundcard_rolloff():
    profile = get_profile("ofdm-cable")
    rng = np.random.default_rng(303)
    payload = rng.integers(0, 256, size=profile.chunk_payload_bytes, dtype=np.uint8).tobytes()
    header_fec, body_interleaved = _encode_rs_packet(payload, profile, seed=33)
    audio = modulate_ofdm_frame(header_fec, body_interleaved, profile, amplitude=0.8)

    # Simulate consumer soundcard DAC/ADC anti-aliasing roll-off above 20.5 kHz
    lpf = butter(6, 20500.0, btype="low", fs=profile.sample_rate, output="sos")
    rolled = sosfilt(lpf, audio.astype(np.float64)).astype(np.float32)
    noisy = _add_awgn(rolled, snr_db=28.0, rng=rng)

    _, plain, _, _ = _decode_ofdm_rs_packet(noisy, profile, len(body_interleaved))
    assert plain == payload


# =========================================================
# 6. 3D Room Reverberation Simulation (pyroomacoustics)
# =========================================================


def _simulate_room(
    audio: np.ndarray,
    sample_rate: int,
    room_dim: list[float],
    src_pos: list[float],
    mic_pos: list[float],
    rt60: float,
    snr_db: float,
    seed: int,
) -> np.ndarray:
    pra = pytest.importorskip("pyroomacoustics")
    e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)
    room = pra.ShoeBox(
        room_dim,
        fs=sample_rate,
        materials=pra.Material(e_absorption),
        max_order=min(max_order, 12),
    )
    room.add_source(src_pos, signal=audio.astype(np.float64))
    room.add_microphone(mic_pos)
    room.simulate()
    rx = room.mic_array.signals[0].astype(np.float32)
    peak = float(np.max(np.abs(rx)))
    if peak > 0:
        rx = rx / peak * 0.8
    rng = np.random.default_rng(seed)
    return _add_awgn(rx, snr_db=snr_db, rng=rng)


def test_ofdm_air_robust_3d_room_2m():
    profile = get_profile("ofdm-air-robust")
    rng = np.random.default_rng(401)
    payload = rng.integers(0, 256, size=profile.chunk_payload_bytes, dtype=np.uint8).tobytes()
    header_fec, body_interleaved = _encode_rs_packet(payload, profile, seed=41)
    audio = modulate_ofdm_frame(header_fec, body_interleaved, profile, amplitude=0.8)

    rx = _simulate_room(
        audio,
        sample_rate=profile.sample_rate,
        room_dim=[5.0, 4.0, 3.0],
        src_pos=[1.5, 2.0, 1.0],
        mic_pos=[3.5, 2.0, 1.0],  # 2.0 m separation
        rt60=0.40,
        snr_db=15.0,
        seed=401,
    )
    _, plain, _, _ = _decode_ofdm_rs_packet(rx, profile, len(body_interleaved))
    assert plain == payload


def test_ofdm_air_fast_3d_room_08m():
    profile = get_profile("ofdm-air-fast")
    rng = np.random.default_rng(402)
    payload = rng.integers(0, 256, size=profile.chunk_payload_bytes, dtype=np.uint8).tobytes()
    header_fec, body_interleaved = _encode_rs_packet(payload, profile, seed=42)
    audio = modulate_ofdm_frame(header_fec, body_interleaved, profile, amplitude=0.8)

    rx = _simulate_room(
        audio,
        sample_rate=profile.sample_rate,
        room_dim=[4.5, 3.5, 2.8],
        src_pos=[1.8, 1.7, 0.9],
        mic_pos=[2.6, 1.7, 0.9],  # 0.8 m close range
        rt60=0.25,
        snr_db=22.0,
        seed=402,
    )
    _, plain, _, _ = _decode_ofdm_rs_packet(rx, profile, len(body_interleaved))
    assert plain == payload
