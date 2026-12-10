"""Automated tests for Phase 5 local-network web app (REST, WebSocket, TLS)."""

import math

from cryptography import x509
import numpy as np
import pytest
from scipy.signal import resample_poly

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from acoustic_modem import MessageStore, encode_frame, get_profile, modulate_frame  # noqa: E402
from acoustic_modem.web import create_app, ensure_self_signed_cert  # noqa: E402


def test_index_and_profiles(tmp_path):
    client = TestClient(create_app(save_dir=tmp_path / "inbox"))

    res = client.get("/")
    assert res.status_code == 200
    assert "Acoustic Modem" in res.text

    res_p = client.get("/api/profiles")
    assert res_p.status_code == 200
    data = res_p.json()
    names = {p["name"] for p in data["profiles"]}
    assert names == {
        "audible-robust",
        "audible-fast",
        "audible-turbo",
        "audible-ultra",
        "ultrasonic",
        "ofdm-air-robust",
        "ofdm-air-fast",
        "ofdm-cable",
    }
    assert data["default"] == "audible-robust"


def test_encode_decode_wav_and_inbox_export(tmp_path):
    inbox = tmp_path / "inbox"
    client = TestClient(create_app(save_dir=inbox))

    # Encode encrypted message to WAV
    enc = client.post(
        "/api/encode",
        json={
            "text": "Hello from Web API! 🎙️ Καλημέρα",
            "profile": "audible-fast",
            "passphrase": "web-secret",
        },
    )
    assert enc.status_code == 200
    assert enc.headers["content-type"] == "audio/wav"
    assert float(enc.headers["x-duration-seconds"]) > 0

    # Wrong passphrase fails with 422
    bad = client.post(
        "/api/decode-wav",
        files={"file": ("msg.wav", enc.content, "audio/wav")},
        data={"profile": "audible-fast", "passphrase": "wrong", "save": "true"},
    )
    assert bad.status_code == 422

    # Correct passphrase decodes and persists
    ok = client.post(
        "/api/decode-wav",
        files={"file": ("msg.wav", enc.content, "audio/wav")},
        data={"profile": "audible-fast", "passphrase": "web-secret", "save": "true"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["text"] == "Hello from Web API! 🎙️ Καλημέρα"
    assert body["encrypted"] is True

    # Inbox endpoint & export endpoints reflect the saved message
    msgs = client.get("/api/messages").json()["messages"]
    assert len(msgs) == 1
    assert msgs[0]["text"] == "Hello from Web API! 🎙️ Καλημέρα"

    exp_txt = client.get("/api/messages/export?format=txt")
    assert exp_txt.status_code == 200
    assert "Hello from Web API!" in exp_txt.text

    exp_jsonl = client.get("/api/messages/export?format=jsonl")
    assert exp_jsonl.status_code == 200
    assert "audible-fast" in exp_jsonl.text


@pytest.mark.parametrize("client_sr", [48000, 44100])
def test_websocket_listen_streaming_and_resampling(tmp_path, client_sr):
    inbox = tmp_path / f"inbox_{client_sr}"
    client = TestClient(create_app(save_dir=inbox))

    profile = get_profile("audible-fast")
    expected_text = f"WebSocket live stream at {client_sr} Hz!"
    audio_48k = modulate_frame(
        encode_frame(expected_text, profile, passphrase="ws-key"),
        profile,
    )

    if client_sr != 48000:
        g = math.gcd(client_sr, 48000)
        stream_audio = resample_poly(audio_48k, client_sr // g, 48000 // g).astype("<f4")
    else:
        stream_audio = audio_48k.astype("<f4")

    received_events = []
    with client.websocket_connect("/ws/listen") as ws:
        ws.send_json(
            {
                "type": "start",
                "profile": "audible-fast",
                "passphrase": "ws-key",
                "sample_rate": client_sr,
                "save": True,
            }
        )
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["client_sample_rate"] == client_sr

        # Stream in 2048-sample binary float32 chunks
        for i in range(0, len(stream_audio), 2048):
            ws.send_bytes(stream_audio[i : i + 2048].tobytes())
        ws.send_json({"type": "stop"})

        while True:
            try:
                ev = ws.receive_json()
            except Exception:
                break
            received_events.append(ev)
            if ev.get("type") == "message":
                break

    types = [e["type"] for e in received_events]
    assert "sync" in types
    assert "header" in types
    assert "message" in types
    msg_ev = next(e for e in received_events if e["type"] == "message")
    assert msg_ev["record"]["text"] == expected_text

    # Verify persisted in shared MessageStore
    stored = MessageStore(inbox).load_all()
    assert len(stored) == 1
    assert stored[0].text == expected_text


def test_self_signed_tls_cert_generation(tmp_path):
    cert_path, key_path = ensure_self_signed_cert(
        tmp_path / "certs", extra_ips=["192.168.1.42"]
    )
    assert cert_path.exists()
    assert key_path.exists()

    cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    dns_names = san.get_values_for_type(x509.DNSName)
    ip_addrs = [str(ip) for ip in san.get_values_for_type(x509.IPAddress)]
    assert "localhost" in dns_names
    assert "127.0.0.1" in ip_addrs
    assert "192.168.1.42" in ip_addrs
