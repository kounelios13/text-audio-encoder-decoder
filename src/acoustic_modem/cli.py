"""Command-line interface for Acoustic Modem v2."""

import argparse
from pathlib import Path
import queue
import random
import sys
import threading
import time

from .audio_io import (
    AudioIOError,
    ReceiverEvent,
    _import_sounddevice,
    list_audio_devices,
    listen_microphone,
    play_audio,
    read_wav,
    write_wav,
)
from .chat import ChatSession
from .crypto import DecryptionError
from .dsp import DSPError, decode_audio_buffer, modulate_transfer
from .framing import (
    FramingError,
    encode_file_transfer,
    encode_text_transfer,
)
from .profiles import DEFAULT_PROFILE, PROFILES, get_profile
from .storage import MessageStore


def _parse_device(raw: str | None) -> int | str | None:
    if raw is None:
        return None
    if raw.isdigit():
        return int(raw)
    return raw


def _load_text_input(text: str | None, file_path: str | None) -> str:
    if text is not None and file_path is not None:
        raise ValueError("Provide either inline text or --file, not both")
    if text is None and file_path is None:
        raise ValueError("Provide either inline text or --file")
    if file_path is not None:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        return path.read_text(encoding="utf-8")
    assert text is not None
    return text


def _validate_amplitude(amplitude: float) -> float:
    if not (0.0 < amplitude <= 1.0):
        raise ValueError(f"Amplitude must be in (0.0, 1.0], got {amplitude}")
    return amplitude


def _cmd_devices() -> int:
    devices = list_audio_devices()
    if not devices:
        print("No audio devices found.")
        return 0

    print(f"{'ID':>3}  {'In':>2}  {'Out':>3}  {'Rate':>7}  Name")
    print("-" * 68)
    for dev in devices:
        tags = []
        if dev.is_default_input:
            tags.append("default in")
        if dev.is_default_output:
            tags.append("default out")
        tag_str = f"  [{', '.join(tags)}]" if tags else ""
        print(
            f"{dev.index:>3}  {dev.max_input_channels:>2}  "
            f"{dev.max_output_channels:>3}  {int(dev.default_sample_rate):>7}  "
            f"{dev.name}{tag_str}"
        )
    return 0


def _build_transfer_chunks(args: argparse.Namespace, profile) -> tuple[list[bytes], str]:
    if args.text is not None and args.file is not None:
        raise ValueError("Provide either inline text or --file, not both")
    if args.text is None and args.file is None:
        raise ValueError("Provide either inline text or --file")

    if args.file is not None:
        path = Path(args.file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        binary_flag = True if getattr(args, "binary", False) else None
        chunks = encode_file_transfer(
            path, profile, passphrase=args.passphrase, binary=binary_flag
        )
        desc = f"{path.name} ({path.stat().st_size} bytes)"
        return chunks, desc

    assert args.text is not None
    chunks = encode_text_transfer(args.text, profile, passphrase=args.passphrase)
    desc = f"{len(args.text.encode('utf-8'))} bytes"
    return chunks, desc


def _cmd_send(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    amplitude = _validate_amplitude(args.amplitude)
    chunks, desc = _build_transfer_chunks(args, profile)

    waveform = modulate_transfer(
        chunks, profile, amplitude=amplitude, repeat=args.repeat
    )
    duration_s = len(waveform) / profile.sample_rate

    print(
        f"Transmitting {desc} "
        f"(profile={profile.name}, chunks={len(chunks)}, repeat={args.repeat}x, "
        f"encrypted={'yes' if args.passphrase else 'no'}, duration={duration_s:.2f}s)..."
    )
    play_audio(waveform, profile.sample_rate, device=_parse_device(args.device))
    print("Transmission complete.")
    return 0


def _cmd_listen(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    store = None if args.no_save else MessageStore(args.save_dir)
    device = _parse_device(args.device)

    print(f"Acoustic Modem v2 Listener — profile={profile.name} ({profile.sample_rate} Hz)")
    print(f"Encryption: {'enabled (passphrase set)' if args.passphrase else 'disabled (plaintext)'}")
    if store is not None:
        print(f"Auto-save inbox: {store.save_dir.resolve()}")
    else:
        print("Auto-save inbox: disabled (--no-save)")
    print("Tip: Disable OS mic Noise Suppression / Windows Voice Clarity for best range.")
    print("Press Ctrl+C to stop.\n")

    last_level_print = 0.0
    level_line_active = False

    def _clear_level_line() -> None:
        nonlocal level_line_active
        if level_line_active:
            sys.stdout.write("\r" + " " * 60 + "\r")
            sys.stdout.flush()
            level_line_active = False

    def _on_level(dbfs: float) -> None:
        nonlocal last_level_print, level_line_active
        now = time.monotonic()
        if now - last_level_print < 0.25:
            return
        last_level_print = now
        bars = max(0, min(20, int((dbfs + 60.0) / 3.0)))
        meter = "#" * bars + "." * (20 - bars)
        sys.stdout.write(f"\r[LISTENING] [{meter}] {dbfs:6.1f} dBFS")
        sys.stdout.flush()
        level_line_active = True

    def _on_event(event: ReceiverEvent) -> None:
        _clear_level_line()
        if event.kind == "sync" and event.sync is not None:
            print(
                f"[SYNC] Chirp detected (SNR: {event.sync.snr_db:.1f} dB, "
                f"score: {event.sync.correlation_score:.2f})"
            )
        elif event.kind == "header" and event.header is not None:
            h = event.header
            chunk_str = (
                f", chunk={h.chunk_index + 1}/{h.total_chunks}"
                if h.total_chunks > 1
                else ""
            )
            print(
                f"[HEADER] Receiving {h.body_len} bytes{chunk_str} "
                f"(encrypted={'yes' if h.is_encrypted else 'no'}, "
                f"compressed={'yes' if h.is_compressed else 'no'}, "
                f"header_fec={h.header_errors_corrected})"
            )
        elif event.kind == "chunk" and event.chunk is not None:
            c = event.chunk
            dup_str = " [duplicate]" if c.duplicate else ""
            print(
                f"[CHUNK {c.received_count}/{c.total_chunks}] "
                f"transfer=0x{c.transfer_id:04X} (idx={c.chunk_index}, "
                f"fec={c.body_errors_corrected} B){dup_str}"
            )
        elif event.kind == "message" and event.message is not None and event.sync is not None:
            m = event.message
            fec_total = m.header_errors_corrected + m.body_errors_corrected
            if m.payload_type == "file":
                print(
                    f"[FILE] {m.filename} ({len(m.data)} bytes, "
                    f"chunks={m.total_chunks}, FEC={fec_total} B, "
                    f"sha256={m.sha256[:12]}...)"
                )
            else:
                print(f"[MESSAGE] (chunks={m.total_chunks}, FEC corrected {fec_total} B):\n{m.text}")
            if store is not None:
                saved = store.save(m, event.sync, profile.name)
                if saved.saved_file:
                    print(f"[SAVED FILE] -> {store.save_dir / saved.saved_file}")
                else:
                    print(f"[SAVED] -> {store.jsonl_path}")
            print("-" * 60)
        elif event.kind == "error":
            print(f"[ERROR] {event.error}")

    try:
        listen_microphone(
            profile=profile,
            on_event=_on_event,
            passphrase=args.passphrase,
            device=device,
            on_level=_on_level,
            sync_threshold=args.threshold,
        )
    except KeyboardInterrupt:
        pass
    finally:
        _clear_level_line()
        print("Listener stopped.")
    return 0


def _cmd_encode_wav(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    amplitude = _validate_amplitude(args.amplitude)
    chunks, desc = _build_transfer_chunks(args, profile)

    waveform = modulate_transfer(
        chunks, profile, amplitude=amplitude, repeat=args.repeat
    )
    out_path = write_wav(args.output, waveform, profile.sample_rate)
    duration_s = len(waveform) / profile.sample_rate

    print(f"WAV written: {out_path}")
    print(
        f"Profile: {profile.name} | Payload: {desc} | Chunks: {len(chunks)} | "
        f"Repeat: {args.repeat}x | Encrypted: {'yes' if args.passphrase else 'no'} | "
        f"Duration: {duration_s:.2f}s"
    )
    return 0


def _cmd_decode_wav(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    samples, _ = read_wav(args.wav, target_sample_rate=profile.sample_rate)
    msg, sync = decode_audio_buffer(
        samples,
        profile,
        passphrase=args.passphrase,
        sync_threshold=args.threshold,
    )

    fec_total = msg.header_errors_corrected + msg.body_errors_corrected
    print(
        f"[DECODED] profile={profile.name} | type={msg.payload_type} | "
        f"chunks={msg.total_chunks} | SNR={sync.snr_db:.1f} dB | "
        f"encrypted={'yes' if msg.encrypted else 'no'} | "
        f"compressed={'yes' if msg.compressed else 'no'} | FEC={fec_total} B"
    )
    print(msg.text)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if msg.payload_type == "file":
            out_path.write_bytes(msg.data)
            print(f"Saved binary file to: {out_path}")
        else:
            out_path.write_text(msg.text, encoding="utf-8")
            print(f"Saved text to: {out_path}")

    if args.save_dir:
        store = MessageStore(args.save_dir)
        saved = store.save(msg, sync, profile.name)
        if saved.saved_file:
            print(f"Saved file to inbox: {store.save_dir / saved.saved_file}")
        print(f"Saved to inbox: {store.jsonl_path}")

    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from .web import create_app, ensure_self_signed_cert, get_lan_ip
    except ImportError as exc:
        raise AudioIOError(
            "Web dependencies not installed. Run 'pip install -e \".[web]\"'."
        ) from exc

    app = create_app(save_dir=args.save_dir)
    scheme = "https" if args.https else "http"
    ssl_kwargs: dict[str, str] = {}

    if args.https:
        cert_dir = Path(args.cert_dir).expanduser()
        cert_path, key_path = ensure_self_signed_cert(cert_dir)
        ssl_kwargs["ssl_certfile"] = str(cert_path)
        ssl_kwargs["ssl_keyfile"] = str(key_path)
        print(f"TLS certificate: {cert_path}")

    print(f"Acoustic Modem v2 Web App (inbox: {Path(args.save_dir).resolve()})")
    print(f"  Local URL : {scheme}://127.0.0.1:{args.port}")
    lan_ip = get_lan_ip()
    if args.host in ("0.0.0.0", "::") and lan_ip:
        print(f"  LAN URL   : {scheme}://{lan_ip}:{args.port}")
        if not args.https:
            print(
                "  Note: Browsers require --https for microphone access on LAN IPs."
            )
    print("Press Ctrl+C to stop.\n")

    uvicorn.run(app, host=args.host, port=args.port, **ssl_kwargs)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    amplitude = _validate_amplitude(args.amplitude)
    store = None if args.no_save else MessageStore(args.save_dir)
    in_dev = _parse_device(args.input_device)
    out_dev = _parse_device(args.output_device)
    ack_timeout = args.ack_timeout or (14.0 if profile.name == "audible-fast" else 24.0)

    session = ChatSession(
        profile=profile,
        sender_name=args.name,
        passphrase=args.passphrase,
        amplitude=amplitude,
        max_retries=args.max_retries,
        sync_threshold=args.threshold,
    )

    sd = _import_sounddevice()
    stop_event = threading.Event()
    tx_mute = threading.Event()
    tx_lock = threading.Lock()
    ack_events: dict[int, threading.Event] = {}
    audio_q: queue.Queue = queue.Queue()

    def _transmit(waveform, label: str) -> None:
        with tx_lock:
            tx_mute.set()
            try:
                play_audio(waveform, profile.sample_rate, device=out_dev)
                time.sleep(0.40)  # post-TX room reverb cooldown
            finally:
                tx_mute.clear()

    def _mic_cb(indata, frames, time_info, status):  # noqa: ARG001
        if tx_mute.is_set():
            return
        audio_q.put(indata[:, 0].copy())

    def _rx_worker() -> None:
        warmup = int(round(0.25 * profile.sample_rate))
        with sd.InputStream(
            samplerate=profile.sample_rate,
            channels=1,
            dtype="float32",
            device=in_dev,
            blocksize=0,
            latency="high",
            callback=_mic_cb,
        ):
            while not stop_event.is_set():
                try:
                    chunk = audio_q.get(timeout=0.1)
                except queue.Empty:
                    for ev in session.check_stalled_transfers():
                        if ev.kind == "tx_audio" and ev.waveform is not None:
                            print(f"\n[NACK ->] Requesting missing chunks {ev.missing_chunks}", flush=True)
                            _transmit(ev.waveform, "nack")
                    continue
                if warmup > 0:
                    if len(chunk) <= warmup:
                        warmup -= len(chunk)
                        continue
                    chunk = chunk[warmup:]
                    warmup = 0

                for ev in session.feed_audio(chunk):
                    if ev.kind == "incoming" and ev.message is not None and ev.sync is not None:
                        print(
                            f"\n[{ev.sender}] (SNR={ev.sync.snr_db:.1f} dB): {ev.text}",
                            flush=True,
                        )
                        if store is not None:
                            store.save(ev.message, ev.sync, profile.name)
                    elif ev.kind == "chunk" and ev.chunk is not None:
                        print(
                            f"\n[CHUNK {ev.chunk.received_count}/{ev.chunk.total_chunks}]",
                            flush=True,
                        )
                    elif ev.kind == "ack" and ev.transfer_id is not None:
                        evt = ack_events.get(ev.transfer_id)
                        if evt is not None:
                            evt.set()
                    elif ev.kind == "tx_audio" and ev.waveform is not None:
                        time.sleep(0.35)  # half-duplex turnaround guard
                        _transmit(ev.waveform, ev.tx_reason or "ctrl")
                    elif ev.kind == "error":
                        print(f"\n[RX ERROR] {ev.error}", flush=True)

    print(
        f"Acoustic Modem v3 Chat — you={session.sender_name} | "
        f"profile={profile.name} | encrypted={'yes' if args.passphrase else 'no'}"
    )
    print("Type a message and press Enter to transmit. Press Ctrl+C or /quit to exit.\n")

    rx_thread = threading.Thread(target=_rx_worker, daemon=True)
    rx_thread.start()

    try:
        while not stop_event.is_set():
            try:
                line = input(f"{session.sender_name}> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break

            # Carrier-sense: wait briefly if peer is currently transmitting
            wait_start = time.monotonic()
            while session.is_channel_busy and time.monotonic() - wait_start < 10.0:
                time.sleep(0.1)

            tid, chunks, waveform = session.prepare_send(line)
            ev_ack = threading.Event()
            ack_events[tid] = ev_ack

            attempt = 1
            delivered = False
            while True:
                dur = len(waveform) / profile.sample_rate
                print(
                    f"  [TX attempt {attempt}/{args.max_retries + 1}] "
                    f"{len(chunks)} chunk(s), {dur:.1f}s...",
                    flush=True,
                )
                _transmit(waveform, "message")
                print(f"  [Waiting ACK up to {ack_timeout:.0f}s...]", flush=True)
                if ev_ack.wait(timeout=ack_timeout) or session.is_delivered(tid):
                    delivered = True
                    break
                retry_wave = session.build_retry_waveform(tid)
                if retry_wave is None:
                    break
                attempt += 1
                backoff = random.uniform(1.0, 2.5)
                print(f"  [No ACK — retrying in {backoff:.1f}s...]", flush=True)
                time.sleep(backoff)
                waveform = retry_wave

            ack_events.pop(tid, None)
            print("  [✓ Delivered]" if delivered else "  [✗ Unconfirmed (no ACK)]", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        rx_thread.join(timeout=2.0)
        print("\nChat stopped.")
    return 0


def _cmd_tui(args: argparse.Namespace) -> int:
    try:
        from .tui import TuiConfig, run_tui
    except ImportError as exc:
        raise AudioIOError(
            "TUI dependencies not installed. Run 'pip install -e \".[tui]\"'."
        ) from exc

    amplitude = _validate_amplitude(args.amplitude)
    config = TuiConfig(
        profile_name=args.profile,
        mode=args.mode,
        sender_name=args.name,
        passphrase=args.passphrase,
        input_device=_parse_device(args.input_device),
        output_device=_parse_device(args.output_device),
        save_dir=args.save_dir,
        no_save=args.no_save,
        amplitude=amplitude,
        max_retries=args.max_retries,
        ack_timeout=args.ack_timeout,
        sync_threshold=args.threshold,
    )
    run_tui(config)
    return 0


def build_parser() -> argparse.ArgumentParser:
    profile_choices = sorted(PROFILES)
    parser = argparse.ArgumentParser(
        prog="acoustic-modem",
        description="Offline laptop-to-laptop text-to-audio acoustic communicator (v2)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # devices
    sub.add_parser("devices", help="List available system audio input/output devices")

    # send
    p_send = sub.add_parser("send", help="Encode and transmit text or a file over speaker")
    p_send.add_argument("text", nargs="?", default=None, help="UTF-8 text to transmit")
    p_send.add_argument("-f", "--file", default=None, help="Read text or binary file (<= 64 KB)")
    p_send.add_argument(
        "--binary",
        action="store_true",
        help="Send --file as a binary file transfer (preserves filename)",
    )
    p_send.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat all chunks N times for noisy rooms (default: 1)",
    )
    p_send.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_send.add_argument("-p", "--passphrase", default=None, help="Optional encryption passphrase")
    p_send.add_argument("--device", default=None, help="Output audio device ID or name")
    p_send.add_argument(
        "--amplitude",
        type=float,
        default=0.8,
        help="Peak output amplitude in (0.0, 1.0] (default: 0.8)",
    )

    # listen
    p_listen = sub.add_parser("listen", help="Continuously listen on microphone and decode")
    p_listen.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_listen.add_argument("-p", "--passphrase", default=None, help="Optional decryption passphrase")
    p_listen.add_argument("--device", default=None, help="Input audio device ID or name")
    p_listen.add_argument(
        "--save-dir",
        default="./inbox",
        help="Directory for messages.jsonl & messages.txt (default: ./inbox)",
    )
    p_listen.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving decoded messages to disk",
    )
    p_listen.add_argument(
        "--threshold",
        type=float,
        default=0.16,
        help="Chirp sync correlation threshold (default: 0.16)",
    )

    # encode-wav
    p_ewav = sub.add_parser("encode-wav", help="Encode text or a file into a 16-bit PCM WAV file")
    p_ewav.add_argument("text", nargs="?", default=None, help="UTF-8 text to encode")
    p_ewav.add_argument("-f", "--file", default=None, help="Read text or binary file (<= 64 KB)")
    p_ewav.add_argument(
        "--binary",
        action="store_true",
        help="Encode --file as a binary file transfer (preserves filename)",
    )
    p_ewav.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat all chunks N times for noisy rooms (default: 1)",
    )
    p_ewav.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_ewav.add_argument("-p", "--passphrase", default=None, help="Optional encryption passphrase")
    p_ewav.add_argument("-o", "--output", default="message.wav", help="Output WAV file path")
    p_ewav.add_argument(
        "--amplitude",
        type=float,
        default=0.8,
        help="Peak output amplitude in (0.0, 1.0] (default: 0.8)",
    )

    # decode-wav
    p_dwav = sub.add_parser("decode-wav", help="Decode a WAV file into text")
    p_dwav.add_argument("wav", help="Input WAV file path")
    p_dwav.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_dwav.add_argument("-p", "--passphrase", default=None, help="Optional decryption passphrase")
    p_dwav.add_argument("-o", "--output", default=None, help="Optional output text file path")
    p_dwav.add_argument(
        "--save-dir",
        default=None,
        help="Optional inbox directory to append messages.jsonl & messages.txt",
    )
    p_dwav.add_argument(
        "--threshold",
        type=float,
        default=0.16,
        help="Chirp sync correlation threshold (default: 0.16)",
    )

    # web
    p_web = sub.add_parser("web", help="Launch the local-network web application")
    p_web.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (use 0.0.0.0 for LAN access, default: 127.0.0.1)",
    )
    p_web.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000)",
    )
    p_web.add_argument(
        "--https",
        action="store_true",
        help="Serve HTTPS with an auto-generated self-signed cert (needed for LAN mic)",
    )
    p_web.add_argument(
        "--cert-dir",
        default="~/.acoustic_modem/certs",
        help="Directory for auto-generated TLS cert/key (default: ~/.acoustic_modem/certs)",
    )
    p_web.add_argument(
        "--save-dir",
        default="./inbox",
        help="Inbox directory shared with CLI (default: ./inbox)",
    )

    # chat
    p_chat = sub.add_parser(
        "chat", help="Interactive half-duplex two-way acoustic chat with ACK/NACK"
    )
    p_chat.add_argument("--name", default=None, help="Your chat nickname (default: hostname)")
    p_chat.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_chat.add_argument("-p", "--passphrase", default=None, help="Optional shared passphrase")
    p_chat.add_argument("--input-device", default=None, help="Microphone device ID or name")
    p_chat.add_argument("--output-device", default=None, help="Speaker device ID or name")
    p_chat.add_argument("--amplitude", type=float, default=0.8, help="TX amplitude (default: 0.8)")
    p_chat.add_argument("--max-retries", type=int, default=2, help="Max auto-retries (default: 2)")
    p_chat.add_argument(
        "--ack-timeout",
        type=float,
        default=None,
        help="Seconds to wait for ACK before retrying",
    )
    p_chat.add_argument("--save-dir", default="./inbox", help="Inbox directory (default: ./inbox)")
    p_chat.add_argument("--no-save", action="store_true", help="Disable saving chat messages")
    p_chat.add_argument("--threshold", type=float, default=0.16, help="Sync threshold (default: 0.16)")

    # tui
    p_tui = sub.add_parser(
        "tui", help="Launch interactive rich Terminal UI (TUI) dashboard"
    )
    p_tui.add_argument(
        "--mode",
        choices=["chat", "simplex"],
        default="chat",
        help="Initial operating mode: two-way chat or one-way simplex (default: chat)",
    )
    p_tui.add_argument("--name", default=None, help="Your chat nickname (default: hostname)")
    p_tui.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_tui.add_argument("-p", "--passphrase", default=None, help="Optional shared passphrase")
    p_tui.add_argument("--input-device", default=None, help="Microphone device ID or name")
    p_tui.add_argument("--output-device", default=None, help="Speaker device ID or name")
    p_tui.add_argument("--amplitude", type=float, default=0.8, help="TX amplitude (default: 0.8)")
    p_tui.add_argument("--max-retries", type=int, default=2, help="Max auto-retries in chat mode (default: 2)")
    p_tui.add_argument(
        "--ack-timeout",
        type=float,
        default=None,
        help="Seconds to wait for ACK before retrying in chat mode",
    )
    p_tui.add_argument("--save-dir", default="./inbox", help="Inbox directory (default: ./inbox)")
    p_tui.add_argument("--no-save", action="store_true", help="Disable loading/saving inbox messages")
    p_tui.add_argument("--threshold", type=float, default=0.16, help="Sync threshold (default: 0.16)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "devices":
            return _cmd_devices()
        if args.command == "send":
            return _cmd_send(args)
        if args.command == "listen":
            return _cmd_listen(args)
        if args.command == "encode-wav":
            return _cmd_encode_wav(args)
        if args.command == "decode-wav":
            return _cmd_decode_wav(args)
        if args.command == "web":
            return _cmd_web(args)
        if args.command == "chat":
            return _cmd_chat(args)
        if args.command == "tui":
            return _cmd_tui(args)
    except (
        ValueError,
        FileNotFoundError,
        AudioIOError,
        DSPError,
        FramingError,
        DecryptionError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
