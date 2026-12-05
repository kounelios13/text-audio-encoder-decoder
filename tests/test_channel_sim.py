"""DSP unit tests and simulated noisy-room channel tests (Phase 2)."""

import numpy as np
import pytest
from scipy.signal import resample

from acoustic_modem import (
    apply_bandpass,
    decode_audio_buffer,
    detect_chirp,
    encode_frame,
    get_profile,
    modulate_frame,
)


def _add_awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix additive white Gaussian noise at a target SNR (measured on active signal)."""
    active = signal[np.abs(signal) > 0.01]
    sig_power = float(np.mean(active**2)) if active.size else float(np.mean(signal**2))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return (signal + noise).astype(np.float32)


def _add_pink_noise(
    signal: np.ndarray, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Mix 1/f pink noise at a target SNR."""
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


# =========================================================
# 1. Clean loopback, position/gain invariance & noise floor
# =========================================================


@pytest.mark.parametrize(
    "profile_name",
    ["audible-robust", "audible-fast", "audible-turbo", "audible-ultra", "ultrasonic"],
)
def test_clean_loopback_all_profiles(profile_name):
    profile = get_profile(profile_name)
    msg = "Hello over air! 🎙️ Καλημέρα"
    frame = encode_frame(msg, profile, passphrase="room-password")
    audio = modulate_frame(frame, profile)

    decoded, sync = decode_audio_buffer(audio, profile, passphrase="room-password")
    assert decoded.text == msg
    assert decoded.encrypted is True
    assert decoded.header_errors_corrected == 0
    assert decoded.body_errors_corrected == 0
    assert sync.correlation_score > 0.8


def test_sync_position_and_gain_invariance():
    profile = get_profile("audible-robust")
    msg = "Gain and offset invariance check."
    frame = encode_frame(msg, profile)
    audio = modulate_frame(frame, profile)

    # Prepend 0.85 s silence and attenuate volume to 5%
    lead = np.zeros(int(0.85 * profile.sample_rate), dtype=np.float32)
    attenuated = np.concatenate([lead, audio * 0.05])

    decoded, sync = decode_audio_buffer(attenuated, profile)
    assert decoded.text == msg
    assert sync.correlation_score > 0.8


@pytest.mark.parametrize(
    "profile_name",
    ["audible-robust", "audible-fast", "audible-turbo", "audible-ultra", "ultrasonic"],
)
def test_no_false_positive_on_pure_noise_and_silence(profile_name):
    profile = get_profile(profile_name)
    rng = np.random.default_rng(42)

    silence = np.zeros(5 * profile.sample_rate, dtype=np.float32)
    assert detect_chirp(apply_bandpass(silence, profile), profile) is None

    noise = rng.normal(0.0, 0.2, size=5 * profile.sample_rate).astype(np.float32)
    assert detect_chirp(apply_bandpass(noise, profile), profile) is None


# =========================================================
# 2. Synthetic channel impairments (noise, clock drift, burst)
# =========================================================


@pytest.mark.parametrize("snr_db", [10.0, 5.0, 0.0])
def test_awgn_snr_sweep_audible_robust(snr_db):
    profile = get_profile("audible-robust")
    rng = np.random.default_rng(100 + int(snr_db))
    msg = f"AWGN test at {snr_db} dB SNR — offline acoustic link."
    frame = encode_frame(msg, profile)
    audio = modulate_frame(frame, profile)

    noisy = _add_awgn(audio, snr_db=snr_db, rng=rng)
    decoded, sync = decode_audio_buffer(noisy, profile)
    assert decoded.text == msg
    assert sync.snr_db > 6.0


def test_pink_noise_audible_robust():
    profile = get_profile("audible-robust")
    rng = np.random.default_rng(202)
    msg = "Pink noise (room ambience) resilience test."
    frame = encode_frame(msg, profile)
    audio = modulate_frame(frame, profile)

    noisy = _add_pink_noise(audio, snr_db=5.0, rng=rng)
    decoded, _ = decode_audio_buffer(noisy, profile)
    assert decoded.text == msg


@pytest.mark.parametrize("drift_ppm", [100.0, -100.0])
def test_clock_drift_tracking(drift_ppm):
    profile = get_profile("audible-robust")
    # ~260-byte message (~10+ seconds of audio) to stress cumulative clock drift
    msg = "".join(f"pkt{i:02d}:{(i * 37) % 89:02d} " for i in range(28))
    frame = encode_frame(msg, profile)
    audio = modulate_frame(frame, profile)

    drifted_len = int(round(len(audio) * (1.0 + drift_ppm * 1e-6)))
    drifted = resample(audio, drifted_len).astype(np.float32)

    decoded, _ = decode_audio_buffer(drifted, profile)
    assert decoded.text == msg


def test_burst_noise_clap_recovery():
    profile = get_profile("audible-robust")
    rng = np.random.default_rng(303)
    msg = "This message must survive a sudden loud clap right in the middle!"
    frame = encode_frame(msg, profile)
    audio = modulate_frame(frame, profile).copy()

    # Inject a loud 150 ms noise burst in the middle of the body
    clap_len = int(0.15 * profile.sample_rate)
    mid = len(audio) // 2
    audio[mid : mid + clap_len] = rng.normal(0.0, 1.0, size=clap_len).astype(np.float32)

    decoded, _ = decode_audio_buffer(audio, profile)
    assert decoded.text == msg


# =========================================================
# 3. Realistic 3D room simulation (pyroomacoustics)
# =========================================================


def _simulate_room(
    signal: np.ndarray,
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
    room.add_source(src_pos, signal=signal.astype(np.float64))
    room.add_microphone(mic_pos)
    room.simulate()

    mic_sig = room.mic_array.signals[0].astype(np.float32)
    peak = float(np.max(np.abs(mic_sig)))
    if peak > 0:
        mic_sig = mic_sig / peak * 0.7

    rng = np.random.default_rng(seed)
    return _add_awgn(mic_sig, snr_db=snr_db, rng=rng)


def test_pyroomacoustics_2m_moderate_room():
    profile = get_profile("audible-robust")
    msg = "2-meter room test with moderate reverb and noise."
    frame = encode_frame(msg, profile, passphrase="room-key")
    audio = modulate_frame(frame, profile)

    rx = _simulate_room(
        audio,
        sample_rate=profile.sample_rate,
        room_dim=[6.0, 5.0, 3.0],
        src_pos=[1.5, 2.5, 1.0],
        mic_pos=[3.5, 2.5, 1.0],  # 2.0 m apart
        rt60=0.35,
        snr_db=8.0,
        seed=401,
    )
    decoded, _ = decode_audio_buffer(rx, profile, passphrase="room-key")
    assert decoded.text == msg
    assert decoded.encrypted is True


def test_pyroomacoustics_4_5m_reverberant_noisy_room():
    profile = get_profile("audible-robust")
    msg = "4.5-meter noisy reverberant room test!"
    frame = encode_frame(msg, profile)
    audio = modulate_frame(frame, profile)

    rx = _simulate_room(
        audio,
        sample_rate=profile.sample_rate,
        room_dim=[6.0, 5.0, 3.0],
        src_pos=[0.8, 1.2, 1.0],
        mic_pos=[5.2, 2.1, 1.1],  # ~4.5 m apart
        rt60=0.55,
        snr_db=3.0,
        seed=402,
    )
    decoded, _ = decode_audio_buffer(rx, profile)
    assert decoded.text == msg


@pytest.mark.parametrize("profile_name", ["audible-fast", "audible-turbo", "ultrasonic"])
def test_pyroomacoustics_1m_quiet_room(profile_name):
    profile = get_profile(profile_name)
    msg = f"1-meter room test for {profile_name} profile."
    frame = encode_frame(msg, profile)
    audio = modulate_frame(frame, profile)

    rx = _simulate_room(
        audio,
        sample_rate=profile.sample_rate,
        room_dim=[5.0, 4.0, 2.8],
        src_pos=[2.0, 2.0, 1.0],
        mic_pos=[3.0, 2.0, 1.0],  # 1.0 m apart
        rt60=0.25,
        snr_db=12.0,
        seed=403,
    )
    decoded, _ = decode_audio_buffer(rx, profile)
    assert decoded.text == msg


# =========================================================
# 3. High-speed Multi-tone MFSK profiles (turbo & ultra)
# =========================================================


@pytest.mark.parametrize(
    "profile_name,snr_db",
    [
        ("audible-turbo", 12.0),
        ("audible-turbo", 8.0),
        ("audible-ultra", 16.0),
        ("audible-ultra", 12.0),
    ],
)
def test_mfsk_awgn_snr_resilience(profile_name, snr_db):
    profile = get_profile(profile_name)
    rng = np.random.default_rng(500 + int(snr_db))
    msg = f"MFSK AWGN test ({profile_name} @ {snr_db} dB SNR) — fast acoustic link!"
    frame = encode_frame(msg, profile, passphrase="mfsk-secret")
    audio = modulate_frame(frame, profile)
    noisy = _add_awgn(audio, snr_db=snr_db, rng=rng)

    decoded, _ = decode_audio_buffer(noisy, profile, passphrase="mfsk-secret")
    assert decoded.text == msg
    assert decoded.encrypted is True


@pytest.mark.parametrize("profile_name", ["audible-turbo", "audible-ultra"])
def test_mfsk_clock_drift_and_streaming(profile_name):
    from acoustic_modem import PAYLOAD_FILE, StreamingReceiver, encode_transfer, modulate_transfer

    profile = get_profile(profile_name)
    rng = np.random.default_rng(777)
    # 2 KB incompressible random binary payload (multiple chunks on turbo & ultra)
    raw = rng.bytes(2048)
    chunks = encode_transfer(raw, profile, payload_type=PAYLOAD_FILE, filename="blob.bin")
    audio = modulate_transfer(chunks, profile)

    # Simulate +80 ppm clock drift
    drifted_len = int(round(len(audio) * (1.0 + 80e-6)))
    drifted = resample(audio, drifted_len).astype(np.float32)

    rx = StreamingReceiver(profile=profile)
    events = []
    step = 4096
    for i in range(0, len(drifted), step):
        events.extend(rx.feed(drifted[i : i + step]))
    events.extend(rx.flush())

    msg_events = [e for e in events if e.kind == "message" and e.message is not None]
    assert len(msg_events) == 1
    assert msg_events[0].message.data == raw
    assert msg_events[0].message.filename == "blob.bin"


def test_mfsk_10kb_transfer_speedup():
    from acoustic_modem import PAYLOAD_FILE, encode_transfer, modulate_transfer

    rng = np.random.default_rng(999)
    raw_10kb = rng.bytes(10_000)

    turbo = get_profile("audible-turbo")
    ultra = get_profile("audible-ultra")

    turbo_chunks = encode_transfer(raw_10kb, turbo, payload_type=PAYLOAD_FILE, filename="a.bin")
    ultra_chunks = encode_transfer(raw_10kb, ultra, payload_type=PAYLOAD_FILE, filename="a.bin")

    turbo_wave = modulate_transfer(turbo_chunks, turbo)
    ultra_wave = modulate_transfer(ultra_chunks, ultra)

    turbo_dur = len(turbo_wave) / turbo.sample_rate
    ultra_dur = len(ultra_wave) / ultra.sample_rate

    # Compare against legacy audible-robust (~4600s for 10 KB)
    assert turbo_dur < 210.0, f"audible-turbo 10 KB took {turbo_dur:.1f}s (expected < 210s)"
    assert ultra_dur < 55.0, f"audible-ultra 10 KB took {ultra_dur:.1f}s (expected < 55s)"

    # Verify full decode of 10 KB on audible-ultra
    decoded, _ = decode_audio_buffer(ultra_wave, ultra)
    assert decoded.data == raw_10kb
