# Acoustic Modem v2 — Architecture & Phase 1 Blueprint

> **Status:** Planning complete. Ready to begin Phase 1 implementation.  
> **Legacy Reference:** Keep `main.py` untouched as the v1 WAV-only reference implementation.

---

## 1. Agreed Requirements & Decisions

- **Goal:** Offline, one-way (simplex) laptop-to-laptop text communication over air (speaker → microphone).
- **Target Platforms:** Python 3.10+ running on **Linux** and **Windows 10/11**.
- **Acoustic Environment:** Noisy room / longer range (**2–5+ meters**).
- **Audio Profiles:** Configurable profiles supporting both **audible** (default, robust long-range) and **ultrasonic** (near-inaudible, short-range).
- **Payload Scope (v2):** Short UTF-8 text messages up to **1 KB** (1024 bytes).
- **Security:** Optional **passphrase-based authenticated encryption** (`AES-256-GCM` + `scrypt`) included from the start.
- **Receiver UX (v2):** Continuous **CLI listener** with live status (input device, level/SNR, sync detected, decoding progress, FEC stats) + **auto-save** decoded messages to disk (`JSONL` + human-readable `.txt`).
- **Dependencies:** Standard cross-platform Python DSP/audio stack:
  - `sounddevice` (PortAudio; bundled on Windows, `libportaudio2` on Linux)
  - `numpy`
  - `scipy`
  - `reedsolo`
  - `cryptography`
  - `pytest` (dev/test)
  - `pyroomacoustics` (optional dev/test — 3D acoustic room & reverb simulation)

---

## 2. High-Level v2 Architecture

```text
Sender (Laptop A)
  UTF-8 Text (<= 1 KB)
    -> Optional zlib compression (only if smaller)
    -> Optional AES-256-GCM encryption (scrypt key derivation) OR CRC32 (plaintext)
    -> Protected Header (4B + 6B RS-ECC) + Body (RS-ECC + Matrix Interleaver)
    -> Linear FM Sync Chirp (250 ms + 50 ms guard) + 2-FSK / 4-FSK Modulator (48 kHz)
    -> Speaker via sounddevice (or WAV export for testing)

         ~~~~ Air Channel (2–5+ m, ambient noise, reverb, clock drift) ~~~~

Receiver (Laptop B)
  Microphone Stream (48 kHz mono float32 via sounddevice)
    -> Butterworth Bandpass Filter (matched to active profile)
    -> Normalized FFT Chirp Matched-Filter Detector (sample-accurate sync)
    -> FSK Demodulator (Goertzel / FFT energy + guard intervals + timing refinement)
    -> Matrix De-interleaver + Reed-Solomon FEC Decode
    -> Decrypt + Decompress (or verify CRC32)
    -> CLI Live Status + Auto-save to inbox (messages.jsonl + messages.txt)
```

---

## 3. Target Repository Layout

```text
text-audio-encoder-decoder/
├── main.py                      # Legacy v1 reference (keep as-is)
├── phase1.md                    # This blueprint
├── pyproject.toml               # Package metadata, dependencies, CLI entrypoint
├── README.md
├── src/
│   └── acoustic_modem/
│       ├── __init__.py
│       ├── profiles.py          # Phase 1: Audio profile definitions
│       ├── crypto.py            # Phase 1: AES-256-GCM + scrypt encryption
│       ├── framing.py           # Phase 1: Header/body framing, zlib, RS-FEC, interleaver
│       ├── dsp.py               # Phase 2: Bandpass, chirp sync, 2-FSK/4-FSK mod/demod
│       ├── audio_io.py          # Phase 3: sounddevice I/O + WAV fallback
│       ├── storage.py           # Phase 3: JSONL + txt inbox persistence
│       └── cli.py               # Phase 4: send, listen, devices, encode-wav, decode-wav
└── tests/
    ├── test_crypto.py           # Phase 1
    ├── test_framing.py          # Phase 1
    └── test_channel_sim.py      # Phase 2 (noisy room + reverb + clock drift simulation)
```

---

## 4. Phase 1 Detailed Specification (Start Here)

Phase 1 delivers the project scaffold and the complete, tested **data/link/security layer** (`profiles.py`, `crypto.py`, `framing.py`) with zero audio hardware dependency yet.

### 4.1 `pyproject.toml`
- Build backend: `setuptools` (`src/` layout).
- Python requirement: `>=3.10`.
- Dependencies: `sounddevice`, `numpy`, `scipy`, `reedsolo`, `cryptography`.
- Optional dev dependencies: `pytest`, `pyroomacoustics`.
- Console script entrypoint: `acoustic-modem = "acoustic_modem.cli:main"`.

### 4.2 `src/acoustic_modem/profiles.py`
Define a frozen `AudioProfile` dataclass and a `PROFILES` registry:

| Field | `audible-robust` (default) | `audible-fast` | `ultrasonic` |
| --- | --- | --- | --- |
| `name` | `"audible-robust"` | `"audible-fast"` | `"ultrasonic"` |
| `sample_rate` | `48000` | `48000` | `48000` |
| `modulation` | `"4fsk"` (2 bits/sym) | `"4fsk"` (2 bits/sym) | `"2fsk"` (1 bit/sym) |
| `frequencies` | `(1200, 1800, 2400, 3000)` | `(1500, 2500, 3500, 4500)` | `(17500, 19000)` |
| `bandpass_hz` | `(1000, 3200)` | `(1300, 4700)` | `(17000, 19500)` |
| `chirp_hz` | `(1100, 3100)` | `(1400, 4600)` | `(17200, 19300)` |
| `chirp_duration_s` | `0.25` | `0.20` | `0.25` |
| `chirp_guard_s` | `0.05` | `0.04` | `0.05` |
| `symbol_duration_s` | `0.06` | `0.03` | `0.06` |
| `guard_duration_s` | `0.02` | `0.01` | `0.02` |
| `fade_duration_s` | `0.005` | `0.003` | `0.005` |
| `rs_body_nsym` | `64` (high redundancy) | `32` | `64` |
| `interleave_depth` | `8` | `4` | `8` |

Provide `get_profile(name: str) -> AudioProfile`.

### 4.3 `src/acoustic_modem/crypto.py`
Optional passphrase-based authenticated encryption:
- **KDF:** `scrypt` (`salt`: 16 random bytes, `n=2**14`, `r=8`, `p=1`, `length=32`) for fast yet strong key derivation on laptops.
- **Cipher:** `AESGCM` (AES-256-GCM) with 12-byte random nonce and 16-byte authentication tag.
- **Wire layout for encrypted payload:** `salt (16 B) || nonce (12 B) || ciphertext_with_tag (N + 16 B)`.
- **Public API:**
  - `encrypt_bytes(plaintext: bytes, passphrase: str) -> bytes`
  - `decrypt_bytes(blob: bytes, passphrase: str) -> bytes` (raises a clean `DecryptionError` on wrong passphrase or tampered ciphertext).

### 4.4 `src/acoustic_modem/framing.py`
Handles turning UTF-8 text (≤ 1024 bytes) into FEC-protected, interleaved frame bytes and back:

1. **Constants & Flags:**
   - `PROTOCOL_VERSION = 2`
   - `MAX_PAYLOAD_BYTES = 1024`
   - `FLAG_ENCRYPTED = 0x01`
   - `FLAG_COMPRESSED = 0x02`
   - `HEADER_RAW_LEN = 4` (`>BBH`: `version`, `flags`, `body_encoded_len`)
   - `HEADER_RS_NSYM = 6` → `HEADER_ENCODED_LEN = 10` bytes (corrects up to 3 corrupted header bytes)

2. **Encode Pipeline (`encode_frame(text: str, profile: AudioProfile, passphrase: str | None = None) -> bytes`):**
   - Encode `text` as UTF-8; reject if `> MAX_PAYLOAD_BYTES`.
   - Try `zlib.compress(raw, level=9)`; use compressed bytes and set `FLAG_COMPRESSED` only if strictly smaller than `raw`.
   - If `passphrase` is provided: encrypt with `crypto.encrypt_bytes()` and set `FLAG_ENCRYPTED`.
   - Else (plaintext): append big-endian `CRC32` (4 bytes).
   - Apply Reed-Solomon FEC (`reedsolo.RSCodec(profile.rs_body_nsym)`) to the body.
   - Apply matrix byte interleaving (`interleave(data, depth=profile.interleave_depth)`).
   - Pack 4-byte header (`version`, `flags`, `len(interleaved_body)`) and encode with `RSCodec(HEADER_RS_NSYM)` (10 bytes total).
   - Return `encoded_header + interleaved_body`.

3. **Decode Pipeline:**
   - `decode_header(header_bytes: bytes) -> FrameHeader`: RS-decode the 10-byte header, validate `version == 2`, return `FrameHeader(version, flags, body_len, header_errors_corrected)`.
   - `decode_body(body_bytes: bytes, header: FrameHeader, profile: AudioProfile, passphrase: str | None = None) -> DecodedMessage`:
     - De-interleave `body_bytes`.
     - RS-decode body and record number of corrected byte errors.
     - If `FLAG_ENCRYPTED`: require `passphrase` and decrypt with `crypto.decrypt_bytes()`.
     - Else: verify trailing `CRC32`.
     - If `FLAG_COMPRESSED`: `zlib.decompress()`.
     - Decode UTF-8 and return `DecodedMessage(text, encrypted, compressed, header_errors_corrected, body_errors_corrected)`.

### 4.5 Phase 1 Unit Tests & Acceptance Criteria
- **`tests/test_crypto.py`**:
  - Round-trip encrypt/decrypt with ASCII and Unicode text.
  - Wrong passphrase raises `DecryptionError`.
  - Bit-flip in salt, nonce, ciphertext, or tag raises `DecryptionError`.
- **`tests/test_framing.py`**:
  - Plaintext round-trip (short text, max 1024-byte text, Unicode/emoji).
  - Encrypted round-trip + wrong/missing passphrase error handling.
  - Compression flag activates for compressible text and stays off for tiny/incompressible text.
  - **FEC resilience:** corrupt up to 3 bytes in the header and confirm recovery.
  - **Burst-error resilience:** zero out / corrupt a contiguous burst of bytes in the interleaved body and confirm full recovery via de-interleaving + Reed-Solomon.
  - Unrecoverable corruption raises a clear framing/FEC error.
- **Done when:** `pytest` passes 100% cleanly on both Linux and Windows 10/11.

---

## 5. Subsequent Phases (Overview)

- **Phase 2 — DSP Engine (`dsp.py` + `tests/test_channel_sim.py`):**
  - Butterworth bandpass filter (`scipy.signal.sosfilt`), Linear FM chirp generator & normalized FFT matched-filter detector, 2-FSK/4-FSK modulator/demodulator with guard intervals and symbol timing refinement.
  - **Acoustic Channel Simulator (`tests/test_channel_sim.py`):**
    - Use **`pyroomacoustics`** (`ShoeBox` room model with Image Source Method) to simulate realistic 3D rooms (e.g., `6m × 5m × 3m`, `rt60` = `0.3–0.7 s`) with speaker and mic placed `2–5 m` apart.
    - Mix in additive white/pink noise and real ambient noise clips at controlled SNR sweep levels (e.g., `+10 dB`, `+5 dB`, `0 dB`, `-3 dB`) to measure decode success rate and FEC byte-error counts.
    - Inject hardware impairments: `scipy.signal.resample` for **±50–100 ppm clock drift** (simulating two independent laptop sound cards), bandpass/lowpass roll-off (simulating cheap laptop speakers/mics), and random burst noise spikes.
    - Fallback lightweight `scipy` mode (synthetic exponential-decay impulse response + AWGN) so fast unit tests still run if `pyroomacoustics` is not installed.
- **Phase 3 — Cross-Platform Audio I/O & Storage (`audio_io.py`, `storage.py`):**
  - `sounddevice` playback and non-blocking `InputStream` capture queue, device enumeration, WAV fallback (`encode-wav` / `decode-wav`), and `messages.jsonl` + `messages.txt` inbox persistence.
- **Phase 4 — CLI & Two-Laptop Field Testing (`cli.py`, `README.md`):**
  - `send`, `listen`, `devices`, `encode-wav`, `decode-wav` commands with live status output.
  - Real-world testing across Linux ↔ Windows 10/11 at 1m, 3m, 5m + OS setup notes (PortAudio on Linux, disabling Windows 11 Audio Enhancements / Voice Clarity).

---

## 6. Single-Device Testing Strategy (Without a Second Laptop)

When only one laptop is available, test all layers progressively using these four methods:

### 6.1 Software Room Simulation (DSP & Reliability Benchmarks)
- Run `pytest tests/test_channel_sim.py` using **`pyroomacoustics`** (3D room geometry, `2–5 m` distance, `RT60` reverb) + SNR sweeps + clock drift (`±100 ppm`) + burst noise.
- Optionally convolve test WAVs with real Room Impulse Responses (e.g., OpenAIR / MIT IR datasets) and real background noise recordings (café, street, HVAC) via `scipy.signal.fftconvolve`.

### 6.2 Virtual Audio Loopback (Real-Time `send` ↔ `listen` on One Machine)
Run `acoustic-modem listen` and `acoustic-modem send` in two terminals simultaneously without acoustic feedback:
- **Linux (PipeWire / PulseAudio):**
  - Create a virtual sink:
    ```bash
    pactl load-module module-null-sink sink_name=virtual_air
    ```
  - Route `send` to `virtual_air` and `listen` to `virtual_air.monitor` (via `--device` or visually using **qpwgraph** / **Helvum** on PipeWire, or **pavucontrol** on PulseAudio).
  - Play a background noise track into `virtual_air` at the same time to test live noisy streaming.
- **Windows 10/11:**
  - **VB-Cable** (free): routes `CABLE Input` (sender) directly to `CABLE Output` (receiver).
  - **VoiceMeeter** (free): lets you mix the sender output + a background noise audio source into one virtual microphone input.

### 6.3 Single-Laptop Real-Air Loopback (Hardware & Ultrasonic Check)
- Run `listen` and `send` on the same laptop using the built-in speaker and microphone.
- To test distance and room reverb, connect a **Bluetooth or external speaker** placed `2–5 m` away while the laptop's built-in mic listens.
- Essential for verifying real speaker/mic frequency roll-off (especially for the `ultrasonic` profile) and checking that OS audio processing (Windows 11 Voice Clarity / Linux noise suppression) isn't filtering out FSK tones.

### 6.4 Phone as a Quick Second Device
- Generate a test file with `acoustic-modem encode-wav "test" -o test.wav`, play it from a **phone** `3–5 m` away (with ambient noise/music in the room), and decode it live with `acoustic-modem listen` on the laptop.

---

## 7. Post-v2 Future Roadmap

1. **Local-Network Web App (Receiver UI):** Receiver opens a web app on the local network, clicks a **"Listen"** button to capture microphone audio (Web Audio API / `AudioWorklet`), decodes incoming messages, and stores them.
2. **Interactive Two-Way Chat:** Half-duplex turn-taking protocol with audio ACK/NACK frames and automatic retries.
3. **Rich Terminal UI (TUI):** Live audio level bar, SNR/spectrum meter, profile switcher, and scrollable message history (`textual` / `rich`).
4. **Multi-Packet Chunking & File Transfer:** Sequence-numbered frames for >1 KB messages and arbitrary binary files.
