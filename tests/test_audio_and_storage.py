"""Unit tests for WAV I/O, StreamingReceiver state machine, and MessageStore."""

import math
import wave

import numpy as np
import pytest
from scipy.signal import resample_poly

from acoustic_modem import (
    AudioIOError,
    MessageStore,
    StreamingReceiver,
    decode_audio_buffer,
    encode_frame,
    get_profile,
    modulate_frame,
    read_wav,
    write_wav,
)


def _feed_in_chunks(
    receiver: StreamingReceiver,
    samples: np.ndarray,
    chunk_size: int = 2048,
):
    events = []
    for i in range(0, len(samples), chunk_size):
        events.extend(receiver.feed(samples[i : i + chunk_size]))
    events.extend(receiver.flush())
    return events


# =========================================================
# 1. WAV file read / write / downmix / resample
# =========================================================


def test_wav_mono_roundtrip(tmp_path):
    profile = get_profile("audible-robust")
    msg = "WAV round-trip test 🎙️"
    frame = encode_frame(msg, profile, passphrase="wav-secret")
    audio = modulate_frame(frame, profile)

    wav_path = tmp_path / "out.wav"
    write_wav(wav_path, audio, profile.sample_rate)

    loaded, sr = read_wav(wav_path, target_sample_rate=profile.sample_rate)
    assert sr == profile.sample_rate
    assert loaded.dtype == np.float32

    decoded, _ = decode_audio_buffer(loaded, profile, passphrase="wav-secret")
    assert decoded.text == msg


def test_wav_stereo_44100_downmix_and_resample(tmp_path):
    profile = get_profile("audible-fast")
    msg = "Stereo 44.1kHz WAV resampled to 48kHz!"
    frame = encode_frame(msg, profile)
    audio_48k = modulate_frame(frame, profile)

    # Downsample to 44100 Hz and duplicate into stereo 16-bit PCM WAV
    g = math.gcd(44100, 48000)
    audio_44k = resample_poly(audio_48k, 44100 // g, 48000 // g)
    pcm_mono = np.round(np.clip(audio_44k, -1.0, 1.0) * 32767.0).astype("<i2")
    pcm_stereo = np.column_stack([pcm_mono, pcm_mono]).ravel()

    wav_path = tmp_path / "stereo_44k.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(pcm_stereo.tobytes())

    loaded, sr = read_wav(wav_path, target_sample_rate=48000)
    assert sr == 48000
    decoded, _ = decode_audio_buffer(loaded, profile)
    assert decoded.text == msg


def test_read_wav_missing_file_raises(tmp_path):
    with pytest.raises(AudioIOError, match="not found"):
        read_wav(tmp_path / "does_not_exist.wav")


# =========================================================
# 2. StreamingReceiver state machine
# =========================================================


def test_streaming_receiver_single_message_with_leading_noise():
    profile = get_profile("audible-fast")
    rng = np.random.default_rng(701)
    msg = "Streaming over chunk boundaries!"
    audio = modulate_frame(encode_frame(msg, profile), profile)

    # 2.03 seconds of quiet room noise so chirp straddles a 2048-sample chunk boundary
    lead_noise = rng.normal(0.0, 0.02, size=int(2.03 * profile.sample_rate)).astype(
        np.float32
    )
    stream = np.concatenate([lead_noise, audio])

    receiver = StreamingReceiver(profile)
    events = _feed_in_chunks(receiver, stream, chunk_size=2048)

    kinds = [e.kind for e in events]
    assert kinds == ["sync", "header", "message"]
    assert events[-1].message is not None
    assert events[-1].message.text == msg


def test_streaming_receiver_back_to_back_messages():
    profile = get_profile("audible-fast")
    msg1 = "First message in continuous stream."
    msg2 = "Second message right after!"
    audio1 = modulate_frame(encode_frame(msg1, profile), profile)
    audio2 = modulate_frame(encode_frame(msg2, profile), profile)
    gap = np.zeros(int(0.4 * profile.sample_rate), dtype=np.float32)

    stream = np.concatenate([audio1, gap, audio2])
    receiver = StreamingReceiver(profile)
    events = _feed_in_chunks(receiver, stream, chunk_size=2048)

    messages = [e.message.text for e in events if e.kind == "message" and e.message]
    assert messages == [msg1, msg2]


def test_streaming_receiver_recovers_after_corrupted_header():
    profile = get_profile("audible-fast")
    rng = np.random.default_rng(702)

    # Corrupt frame: valid chirp followed by loud noise instead of header
    bad_audio = modulate_frame(encode_frame("broken", profile), profile).copy()
    chirp_end = int(round((0.10 + profile.chirp_duration_s) * profile.sample_rate))
    bad_audio[chirp_end:] = rng.normal(0.0, 0.5, size=len(bad_audio) - chirp_end).astype(
        np.float32
    )

    good_msg = "Recovered cleanly after bad header!"
    good_audio = modulate_frame(encode_frame(good_msg, profile), profile)
    gap = np.zeros(int(0.5 * profile.sample_rate), dtype=np.float32)

    stream = np.concatenate([bad_audio, gap, good_audio])
    receiver = StreamingReceiver(profile)
    events = _feed_in_chunks(receiver, stream, chunk_size=2048)

    errors = [e for e in events if e.kind == "error"]
    messages = [e.message.text for e in events if e.kind == "message" and e.message]
    assert len(errors) >= 1
    assert messages == [good_msg]


def test_streaming_receiver_wrong_passphrase_emits_error_and_continues():
    profile = get_profile("audible-fast")
    enc_audio = modulate_frame(
        encode_frame("secret 1", profile, passphrase="real-password"), profile
    )
    plain_audio = modulate_frame(encode_frame("public 2", profile), profile)
    gap = np.zeros(int(0.4 * profile.sample_rate), dtype=np.float32)

    # Listener has wrong passphrase: first fails decryption, second (plaintext) still decodes
    receiver = StreamingReceiver(profile, passphrase="wrong-password")
    events = _feed_in_chunks(
        receiver, np.concatenate([enc_audio, gap, plain_audio]), chunk_size=2048
    )

    errors = [e for e in events if e.kind == "error"]
    messages = [e.message.text for e in events if e.kind == "message" and e.message]
    assert len(errors) == 1
    assert messages == ["public 2"]


def test_streaming_receiver_updates_rms_level():
    profile = get_profile("audible-robust")
    receiver = StreamingReceiver(profile)

    receiver.feed(np.zeros(2048, dtype=np.float32))
    quiet_db = receiver.last_rms_dbfs

    receiver.feed(np.full(2048, 0.5, dtype=np.float32))
    loud_db = receiver.last_rms_dbfs

    assert quiet_db < -90.0
    assert -7.0 < loud_db < -5.0  # 20*log10(0.5) ≈ -6.02 dBFS


# =========================================================
# 3. MessageStore persistence
# =========================================================


def test_message_store_save_and_load(tmp_path):
    store = MessageStore(tmp_path / "inbox")
    assert store.load_all() == []

    profile = get_profile("audible-robust")
    text = "Saved offline message! Καλημέρα 🎙️"
    audio = modulate_frame(encode_frame(text, profile, passphrase="pw"), profile)
    decoded, sync = decode_audio_buffer(audio, profile, passphrase="pw")

    saved = store.save(decoded, sync, profile.name)
    assert saved.text == text
    assert saved.encrypted is True
    assert saved.profile == "audible-robust"

    loaded = store.load_all()
    assert len(loaded) == 1
    assert loaded[0] == saved

    txt_content = store.txt_path.read_text(encoding="utf-8")
    assert text in txt_content
    assert "audible-robust" in txt_content
    assert "encrypted" in txt_content
