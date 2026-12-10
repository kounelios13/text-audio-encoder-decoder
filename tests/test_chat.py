"""Tests for Phase 7 interactive two-way chat, ACK/NACK ARQ, and /ws/chat."""

import numpy as np
import pytest

from acoustic_modem import (
    ChatSession,
    StreamingReceiver,
    encode_ack_frame,
    encode_nack_frame,
    get_profile,
    modulate_frame,
)


def _deliver_audio(session: ChatSession, waveform: np.ndarray, chunk_size: int = 2048):
    events = []
    for i in range(0, len(waveform), chunk_size):
        events.extend(session.feed_audio(waveform[i : i + chunk_size]))
    events.extend(session.flush())
    return events


def test_ack_and_nack_control_frames_roundtrip():
    profile = get_profile("audible-fast")

    ack_wave = modulate_frame(encode_ack_frame(0x1234), profile)
    nack_wave = modulate_frame(encode_nack_frame(0x5678, [1, 3, 7], profile), profile)
    gap = np.zeros(int(0.3 * profile.sample_rate), dtype=np.float32)

    rx = StreamingReceiver(profile)
    events = []
    stream = np.concatenate([ack_wave, gap, nack_wave])
    for i in range(0, len(stream), 2048):
        events.extend(rx.feed(stream[i : i + 2048]))
    events.extend(rx.flush())

    ack_ev = next(e for e in events if e.kind == "ack")
    nack_ev = next(e for e in events if e.kind == "nack")
    assert ack_ev.header.transfer_id == 0x1234
    assert nack_ev.header.transfer_id == 0x5678
    assert nack_ev.missing_chunks == (1, 3, 7)


def test_two_node_chat_alice_to_bob_with_auto_ack():
    profile = get_profile("audible-fast")
    alice = ChatSession(profile, sender_name="Alice", passphrase="chat-secret")
    bob = ChatSession(profile, sender_name="Bob", passphrase="chat-secret")

    # 1. Alice prepares and transmits a message
    tid, _, tx_wave = alice.prepare_send("Hey Bob, can you hear me?")
    assert not alice.is_delivered(tid)

    # 2. Bob receives Alice's audio -> emits incoming message + automatic ACK waveform
    bob_events = _deliver_audio(bob, tx_wave)
    inc = next(e for e in bob_events if e.kind == "incoming")
    ack_tx = next(e for e in bob_events if e.kind == "tx_audio" and e.tx_reason == "ack")
    assert inc.sender == "Alice"
    assert inc.text == "Hey Bob, can you hear me?"
    assert ack_tx.transfer_id == tid

    # 3. Alice receives Bob's ACK waveform -> marks message delivered!
    alice_events = _deliver_audio(alice, ack_tx.waveform)
    assert any(e.kind == "ack" and e.transfer_id == tid for e in alice_events)
    assert alice.is_delivered(tid)


def test_two_node_selective_nack_retransmits_only_missing_chunk():
    profile = get_profile("audible-fast")
    alice = ChatSession(profile, sender_name="Alice")
    bob = ChatSession(profile, sender_name="Bob")

    # Multi-chunk chat message (~350 incompressible bytes -> >= 2 chunks)
    long_msg = "".join(f"w{i:02d}:{(i * 41) % 97:02d} " for i in range(42))
    tid, chunks, _ = alice.prepare_send(long_msg)
    assert len(chunks) >= 2

    # Simulate Bob receiving ONLY chunk 0 (chunk 1+ dropped by noise)
    bob_partial = _deliver_audio(bob, modulate_frame(chunks[0], profile))
    assert not any(e.kind == "incoming" for e in bob_partial)
    missing = bob.receiver._assembler.missing_chunks(tid)
    assert missing == list(range(1, len(chunks)))

    # Bob sends NACK for the missing chunks -> Alice auto-generates selective retry
    nack_wave = bob.build_nack_waveform(tid, missing)
    alice_events = _deliver_audio(alice, nack_wave)
    retry_tx = next(
        e for e in alice_events if e.kind == "tx_audio" and e.tx_reason == "nack_retry"
    )
    assert list(retry_tx.missing_chunks) == missing

    # Bob receives ONLY the retransmitted missing chunks -> completes & ACKs!
    bob_final = _deliver_audio(bob, retry_tx.waveform)
    inc = next(e for e in bob_final if e.kind == "incoming")
    ack_tx = next(e for e in bob_final if e.kind == "tx_audio" and e.tx_reason == "ack")
    assert inc.text == long_msg
    assert inc.sender == "Alice"

    # Alice receives Bob's ACK -> delivered!
    _deliver_audio(alice, ack_tx.waveform)
    assert alice.is_delivered(tid)


def test_self_echo_is_ignored():
    profile = get_profile("audible-fast")
    alice = ChatSession(profile, sender_name="Alice")
    _, _, tx_wave = alice.prepare_send("Echo test")

    # Feed Alice's own waveform back into Alice's receiver
    events = _deliver_audio(alice, tx_wave)
    assert not any(e.kind == "incoming" for e in events)
    assert not any(e.kind == "tx_audio" for e in events)


def test_web_chat_websocket_end_to_end(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from acoustic_modem.web import create_app

    client = TestClient(create_app(save_dir=tmp_path / "inbox"))
    profile = get_profile("audible-fast")
    peer = ChatSession(profile, sender_name="Bob", passphrase="ws-chat")

    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json(
            {
                "type": "start",
                "profile": "audible-fast",
                "sender": "Alice",
                "passphrase": "ws-chat",
                "sample_rate": 48000,
                "save": True,
            }
        )
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["sender"] == "Alice"

        # Peer sends a message into Alice's /ws/chat
        tid, _, peer_wave = peer.prepare_send("Hello from Bob over WebSocket!")
        stream = peer_wave.astype("<f4")
        for i in range(0, len(stream), 2048):
            ws.send_bytes(stream[i : i + 2048].tobytes())
        ws.send_json({"type": "flush"})

        got = []
        for _ in range(10):
            ev = ws.receive_json()
            got.append(ev)
            if ev.get("type") == "tx_audio" and ev.get("reason") == "ack":
                break

        inc = next(e for e in got if e["type"] == "incoming")
        ack = next(e for e in got if e["type"] == "tx_audio" and e["reason"] == "ack")
        assert inc["sender"] == "Bob"
        assert inc["text"] == "Hello from Bob over WebSocket!"
        assert ack["transfer_id"] == f"{tid:04X}"
        ws.send_json({"type": "stop"})


def test_two_node_v4_chat_ofdm_with_auto_ack():
    profile = get_profile("ofdm-air-fast")
    alice = ChatSession(profile, sender_name="Alice", passphrase="v4-chat-secret")
    bob = ChatSession(profile, sender_name="Bob", passphrase="v4-chat-secret")

    tid, _, tx_wave = alice.prepare_send("Hey Bob over Protocol v4 OFDM!")
    assert not alice.is_delivered(tid)

    bob_events = _deliver_audio(bob, tx_wave)
    inc = next(e for e in bob_events if e.kind == "incoming")
    ack_tx = next(e for e in bob_events if e.kind == "tx_audio" and e.tx_reason == "ack")
    assert inc.sender == "Alice"
    assert inc.text == "Hey Bob over Protocol v4 OFDM!"
    assert ack_tx.transfer_id == tid

    alice_events = _deliver_audio(alice, ack_tx.waveform)
    assert any(e.kind == "ack" and e.transfer_id == tid for e in alice_events)
    assert alice.is_delivered(tid)


def test_two_node_v4_selective_nack_retransmits_missing_chunk():
    profile = get_profile("ofdm-air-fast")
    alice = ChatSession(profile, sender_name="Alice")
    bob = ChatSession(profile, sender_name="Bob")

    # > 4096 incompressible bytes so ofdm-air-fast splits into >= 2 data chunks
    long_msg = "".join(f"w{i:03d}:{(i * 41) % 97:02d} " for i in range(600))
    tid, frames, _ = alice.prepare_send(long_msg)
    # frames = [manifest, data_0, data_1, ...]
    assert len(frames) >= 3

    # Bob receives manifest + data_0 only (data_1 dropped)
    partial_wave = np.concatenate(
        [
            modulate_frame(frames[0], profile),
            np.zeros(int(0.04 * profile.sample_rate), dtype=np.float32),
            modulate_frame(frames[1], profile),
        ]
    )
    bob_partial = _deliver_audio(bob, partial_wave)
    assert not any(e.kind == "incoming" for e in bob_partial)
    assert bob.receiver._checkpoints is not None
    missing = bob.receiver._checkpoints.missing_chunks(tid)
    assert missing == [1]

    nack_wave = bob.build_nack_waveform(tid, missing)
    alice_events = _deliver_audio(alice, nack_wave)
    retry_tx = next(
        e for e in alice_events if e.kind == "tx_audio" and e.tx_reason == "nack_retry"
    )
    assert list(retry_tx.missing_chunks) == [1]

    bob_final = _deliver_audio(bob, retry_tx.waveform)
    inc = next(e for e in bob_final if e.kind == "incoming")
    ack_tx = next(e for e in bob_final if e.kind == "tx_audio" and e.tx_reason == "ack")
    assert inc.text == long_msg
    assert inc.sender == "Alice"

    _deliver_audio(alice, ack_tx.waveform)
    assert alice.is_delivered(tid)


def test_web_chat_websocket_v4_ofdm_end_to_end(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from acoustic_modem.web import create_app

    client = TestClient(create_app(save_dir=tmp_path / "inbox"))
    profile = get_profile("ofdm-air-fast")
    peer = ChatSession(profile, sender_name="Bob", passphrase="ws-v4-chat")

    with client.websocket_connect("/ws/chat") as ws:
        ws.send_json(
            {
                "type": "start",
                "profile": "ofdm-air-fast",
                "sender": "Alice",
                "passphrase": "ws-v4-chat",
                "sample_rate": 48000,
                "save": True,
            }
        )
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["profile"] == "ofdm-air-fast"

        tid, _, peer_wave = peer.prepare_send("Hello from Bob over v4 OFDM WebSocket!")
        stream = peer_wave.astype("<f4")
        for i in range(0, len(stream), 2048):
            ws.send_bytes(stream[i : i + 2048].tobytes())
        ws.send_json({"type": "flush"})

        got = []
        for _ in range(20):
            ev = ws.receive_json()
            got.append(ev)
            if ev.get("type") == "tx_audio" and ev.get("reason") == "ack":
                break

        inc = next(e for e in got if e["type"] == "incoming")
        ack = next(e for e in got if e["type"] == "tx_audio" and e["reason"] == "ack")
        assert inc["sender"] == "Bob"
        assert inc["text"] == "Hello from Bob over v4 OFDM WebSocket!"
        assert ack["transfer_id"] == f"{tid:04X}"
        ws.send_json({"type": "stop"})
