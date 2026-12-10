# Acoustic Modem — Phase 9 Blueprint (OFDM Large-File Profiles & Protocol v4: 5–10+ MB Transfers)

> **Status:** **Completed** — All 4 milestones (9A–9D) implemented and verified across OFDM PHY, Protocol v4, streaming I/O, superframe ARQ, CLI, Web App, and TUI.  
> **Prerequisites:** Phases 1–8 complete (`71/71` tests passing).  
> **Goal of Phase 9:** Add three high-throughput **OFDM** audio profiles (`ofdm-air-robust`, `ofdm-air-fast`, `ofdm-cable`), **Protocol v4** chunked framing with upfront manifest & per-chunk AES-256-GCM encryption, **constant-memory streaming WAV/audio I/O**, **SQLite-backed resumable disk checkpoints**, and **optional two-way superframe windowed ARQ** so users can reliably transfer **5–10+ MB** files (up to **32 MB** default cap on OFDM profiles) while keeping all existing FSK / Protocol v3 profiles 100% backward-compatible.

---

## 1. Agreed Design Decisions

- **Tiered 48 kHz OFDM Profile Lineup:** Introduce 3 new OFDM profiles alongside the 3 existing FSK profiles (which remain unchanged for low-SNR / long-range text & short files):
  1. `ofdm-air-robust` — **QPSK**, long cyclic prefix (`10.67 ms`), heavy RS-FEC (`nsym=64`), targeting moderate/noisy rooms at `1–3 m` (`~8.2 kbps` net).
  2. `ofdm-air-fast` — **16-QAM**, medium cyclic prefix (`4.0 ms`), medium RS-FEC (`nsym=32`), targeting quiet close-range `0.3–1 m` over air (`~29.8 kbps` net).
  3. `ofdm-cable` — **64-QAM**, wideband (`562.5 Hz – 20.06 kHz`), short cyclic prefix (`1.33 ms`), light RS-FEC (`nsym=16`), targeting 3.5 mm AUX / line-in, PipeWire/VB-Cable virtual loopback, and offline WAV (`~85.8 kbps` net → **~8.1 min for 5 MB**, **~16.3 min for 10 MB** incompressible).
- **Protocol v4 for Large/OFDM Transfers:** Keep Protocol v3 untouched for FSK profiles (`64 KB` default cap). Use **Protocol v4** for OFDM profiles with:
  - 32-bit `transfer_id` and 32-bit `chunk_index` / `total_chunks` (eliminating 16-bit ID collisions on disk and chunk-count ceilings).
  - Upfront **Manifest** packet (repeated periodically at superframe boundaries so late-joining or resuming receivers can lock on).
  - Larger chunk payloads (`2 KB – 8 KB`) to amortize preamble/header overhead below 8%.
  - Compact **windowed bitmap NACKs** for selective retransmission.
- **Profile-Dependent Size Caps:** Keep `64 KB` default cap on FSK profiles; allow **32 MB** default cap on OFDM profiles (overridable via `--max-bytes`), with a CLI/UI duration warning when estimated transfer time exceeds 30 minutes.
- **Per-Chunk AEAD + Smart Compression:**
  - **Smart compression:** Inspect magic bytes and probe a 32 KB sample; skip compression entirely for incompressible formats (`.zip`, `.jpg`, `.png`, `.mp4`, `.gz`, `.zst`, high-entropy binaries) and apply per-chunk `zlib` (level 6) on compressible files so random-access chunk reading/retransmission requires `O(1)` RAM.
  - **Per-chunk AES-256-GCM:** Derive one `scrypt` session key per transfer (salt stored in Manifest); encrypt the Manifest (so wrong passphrase fails immediately on packet 0!) and encrypt every data chunk with a deterministic nonce derived from `(transfer_id, chunk_index)` and AAD binding `(version, transfer_id, chunk_index, flags)`. Unencrypted chunks carry a per-chunk `CRC32` so corrupted chunks never poison disk checkpoints.
- **Resumable Disk Checkpoints + Optional Superframe Windowed ARQ:**
  - Persist received chunks atomically in a stdlib `sqlite3` WAL checkpoint store (`<save_dir>/.transfers/checkpoints.db`) so interrupted transfers resume cleanly across restarts.
  - Support optional two-way **superframe windowed ARQ** (`--arq`): transmit a window of `W` chunks (`32` air / `64` cable), pause briefly for an ACK or compact bitmap NACK, retransmit only missing chunks, and run a final end-of-transfer cleanup pass.
  - Also support manual/offline simplex resume (`send --transfer-id <hex> --chunks <ranges>`).
- **Zero New Required Dependencies:** Stay strictly on existing core dependencies (`numpy`, `scipy`, `reedsolo`, `cryptography`, `sounddevice`, plus stdlib `sqlite3`). Accelerate Reed-Solomon decoding via cached `RSCodec` instances and a vectorized NumPy GF(256) zero-syndrome fast path (plus transparent `creedsolo` usage if installed).
- **Full-Stack Coverage:** Core OFDM PHY, Protocol v4 framing/crypto/checkpoints, streaming WAV/audio I/O, CLI, Web App, TUI, and `pyroomacoustics` + 5 MB+ end-to-end tests.

---

## 2. New OFDM Audio Profiles (`profiles.py`)

### 2.1 Profile Configuration Schema
Extend `profiles.py` without breaking existing FSK `AudioProfile` callers:

```python
PhyType = Literal["fsk", "ofdm"]
ModulationType = Literal["2fsk", "4fsk", "qpsk", "16qam", "64qam"]

@dataclass(frozen=True)
class OfdmParams:
    fft_size: int                  # 1024 or 2048 (real baseband via irfft)
    cp_samples: int                # Cyclic prefix length in samples
    active_bin_range: tuple[int, int]  # Inclusive FFT bin indices [k_min, k_max]
    pilot_stride: int              # 1 comb pilot every P bins (both band edges are pilots)
    training_symbols: int          # Known BPSK training OFDM symbols after chirp (2)
    cfr_clip_sigma: float          # Crest-factor soft-clip threshold (e.g., 3.1)
    superframe_chunks: int         # Default ARQ window size W (32 air / 64 cable)
    inter_frame_gap_s: float       # Short silence between consecutive chunks in a burst
```

Add optional defaults to `AudioProfile`:
- `phy: PhyType = "fsk"`
- `protocol_version: int = 3`
- `max_transfer_bytes: int = 65_536`
- `chunk_payload_bytes: int = 191`
- `ofdm: OfdmParams | None = None`

Existing profiles (`audible-robust`, `audible-fast`, `ultrasonic`) keep their exact parameters and `PROFILES` registry keys.

### 2.2 Detailed Profile Specifications (All at `48,000 Hz` Mono)

All three profiles strictly satisfy the Nyquist channel-sampling condition for comb pilots ($P \le N_{\text{fft}} / N_{\text{cp}}$) and place pilots on both band edges to avoid frequency extrapolation errors.

| Parameter | `ofdm-air-robust` | `ofdm-air-fast` | `ofdm-cable` |
| --- | --- | --- | --- |
| **Target Channel** | Moderate/noisy room (1–3 m air) | Quiet close-range (0.3–1 m air) | 3.5 mm AUX / loopback / WAV |
| **Sample Rate (`fs`)** | `48,000 Hz` | `48,000 Hz` | `48,000 Hz` |
| **FFT Size (`N_fft`) / `Δf`** | `2048` / `23.4375 Hz` | `1024` / `46.875 Hz` | `1024` / `46.875 Hz` |
| **Cyclic Prefix (`N_cp` / `T_cp`)** | `512` (`10.67 ms`, ~3.6 m echo) | `192` (`4.00 ms`, ~1.37 m echo) | `64` (`1.33 ms`, DAC/ADC delay) |
| **Symbol Duration (`T_sym`) / Rate** | `53.33 ms` / `18.75 sym/s` | `25.33 ms` / `39.47 sym/s` | `22.67 ms` / `44.12 sym/s` |
| **Active Bins (`k_min..k_max`)** | `26..442` (`417` bins) | `16..306` (`291` bins) | `12..428` (`417` bins) |
| **Passband (Hz)** | `609 Hz – 10,359 Hz` | `750 Hz – 14,344 Hz` | `562.5 Hz – 20,062.5 Hz` |
| **Bandpass Filter (Hz)** | `(500, 10800)` | `(600, 14800)` | `(400, 20600)` |
| **Comb Pilot Stride (`P`) / Pilots** | `4` (`105` pilots) | `5` (`59` pilots) | `8` (`53` pilots) |
| **Data Subcarriers** | `312` | `232` | `364` |
| **Data Modulation (Gray-coded)** | **QPSK** (`2 b/sc`) | **16-QAM** (`4 b/sc`) | **64-QAM** (`6 b/sc`) |
| **Header Modulation** | **QPSK** | **QPSK** | **QPSK** (robust PLCP header) |
| **Raw Bytes / OFDM Symbol** | `78 B` (`624 bits`) | `116 B` (`928 bits`) | `273 B` (`2,184 bits`) |
| **Raw Bitrate** | `11.7 kbps` (`1,462 B/s`) | `36.6 kbps` (`4,579 B/s`) | `96.4 kbps` (`12,044 B/s`) |
| **Body RS-FEC (`nsym` / rate)** | `RS(255, 191)` (`nsym=64`, 74.9%) | `RS(255, 223)` (`nsym=32`, 87.5%) | `RS(255, 239)` (`nsym=16`, 93.7%) |
| **Interleave Depth** | `16` | `12` | `8` |
| **Chunk Payload (`raw_chunk_size`)** | `2,048 B` (~2.0 s/chunk) | `4,096 B` (~1.1 s/chunk) | `8,192 B` (~0.75 s/chunk) |
| **Chirp Sync (`chirp_hz`, dur)** | `(650, 10200)`, `0.08 s` | `(800, 14200)`, `0.06 s` | `(600, 19800)`, `0.05 s` |
| **Inter-Frame Gap / ARQ Window `W`** | `0.06 s` / `32` chunks | `0.04 s` / `32` chunks | `0.02 s` / `64` chunks |
| **Max Transfer Cap (Default)** | `32 MB` | `32 MB` | `32 MB` |
| **Estimated Net Goodput** | **`~8.2 kbps`** (`~1.02 KB/s`) | **`~29.8 kbps`** (`~3.72 KB/s`) | **`~85.8 kbps`** (`~10.7 KB/s`) |
| **Est. Time: 5 MB (incompressible)** | `~85 min` | `~23 min` | **`~8.1 min`** |
| **Est. Time: 10 MB (incompressible)** | `~170 min` | `~47 min` | **`~16.3 min`** |
| **Est. Time: 10 MB (2.5× text/code)** | `~68 min` | `~19 min` | **`~6.5 min`** |

> **Target SNR Floors:** `ofdm-air-robust` ≥ `8–10 dB`, `ofdm-air-fast` ≥ `16–19 dB`, `ofdm-cable` ≥ `24–27 dB` (typical 3.5 mm AUX / loopback delivers `50–80 dB`).

---

## 3. OFDM Physical Layer (`src/acoustic_modem/ofdm.py`)

Create a dedicated, cleanly isolated `ofdm.py` module and dispatch by `profile.phy` inside `dsp.py` and `StreamingReceiver`.

### 3.1 Frame Acoustic Structure (Per Chunk)

```text
+---------------+------------------+--------------------+-------------------+---------------------+
| Linear FM     | Guard            | 2× Training OFDM   | QPSK Header OFDM  | QAM Body OFDM       |
| Sync Chirp    | (10–20 ms)       | Symbols (BPSK)     | Symbol(s) (32 B)  | Symbols (N syms)    |
| (50–80 ms)    |                  | Coarse/Fine Sync + | Robust PLCP hdr   | Interleaved RS body |
|               |                  | Initial H[k] & CFO |                   | + Comb Pilots       |
+---------------+------------------+--------------------+-------------------+---------------------+
```

### 3.2 Transmitter Pipeline (`modulate_ofdm_frame`)
1. **Gray-Coded Constellation Mapping:**
   - Precomputed unit-average-energy LUTs for `QPSK` (`±1/√2`), `16-QAM` (`{±1, ±3}/√10`), and `64-QAM` (`{±1, ±3, ±5, ±7}/√42`).
2. **Deterministic Phase Scrambling:**
   - Multiply all data & pilot bins by a deterministic PRBS phase mask `±1` (seeded per symbol index) to break periodic patterns and lower raw PAPR.
3. **Hermitian Real-Baseband IFFT (`np.fft.irfft`):**
   - Place active subcarriers into bins `[k_min, k_max]` of an `(N_fft // 2 + 1)` complex spectrum (DC and Nyquist = 0); `irfft` produces a strictly real passband waveform directly at `48,000 Hz` without upconversion mixers.
4. **Cyclic Prefix & Raised-Cosine Windowing:**
   - Prepend the last `cp_samples` to each symbol and apply a short raised-cosine overlap/edge taper (`8–16 samples`) to suppress out-of-band spectral splatter.
5. **Crest-Factor Reduction (CFR) & Normalization:**
   - Soft-clip time-domain OFDM symbols at `cfr_clip_sigma * rms` (`~3.1 σ`, ~9.8 dB PAPR) with 1 iteration of frequency-domain out-of-band zeroing so RMS acoustic energy is ~3× higher than naive peak normalization while keeping EVM well below 64-QAM thresholds (`< -32 dB` EVM).
   - Scale to requested `amplitude` (`0.0 < amplitude <= 1.0`).
6. **Two-Part Frame Mapping:**
   - Encode the 32-byte Protocol v4 header into the **first OFDM data symbol** using **QPSK** regardless of the profile's body modulation (since 32 B = 256 bits ≤ `232 × 2 = 464` bits on the smallest profile, the entire header always fits in **1 single QPSK OFDM symbol**, padded with known PRBS bits!).
   - Map the RS-encoded, interleaved chunk body into `ceil(body_len / raw_bytes_per_sym)` symbols using the profile's data constellation (`QPSK` / `16-QAM` / `64-QAM`).

### 3.3 Receiver Pipeline (`demodulate_ofdm_header`, `demodulate_ofdm_body`)
1. **Coarse Sync:** Reuse existing Hilbert-envelope normalized FFT chirp detector (`detect_chirp`), parameterized for the shorter OFDM chirp.
2. **Fine Timing & Initial Channel Estimation (from 2 Identical BPSK Training Symbols):**
   - Cross-correlate received training region against the known time-domain training symbol to lock FFT window start to within `±1 sample` (positioned ~25% into the CP to absorb both pre-cursor filter ringing and post-cursor multipath without ISI).
   - Estimate initial fractional CFO / phase drift between training symbol 1 and training symbol 2:
     $$\hat{\phi}_{\text{cfo}} = \arg\left(\sum_{k \in \mathcal{K}} Y_2[k] Y_1^*[k]\right)$$
   - Estimate initial channel response $\hat{H}_0[k] = \frac{1}{2}(Y_1[k] + Y_2[k] e^{-j\hat{\phi}_{\text{cfo}}}) / X_{\text{train}}[k]$, smoothed across adjacent bins to reduce noise variance.
3. **Per-Symbol Pilot Equalization & Sampling-Clock Drift (SFO) Tracking:**
   - For each OFDM symbol `m`:
     - Extract comb pilots $P_m[k_p]$ and compute raw pilot channel estimates $H_m[k_p] = Y_m[k_p] / X_m[k_p]$.
     - Compute common phase error (CPE) and linear phase slope across frequency $\Delta\theta(k) = a + b \cdot k$ relative to $\hat{H}_{m-1}[k_p]$:
       - Intercept `a` corrects residual CFO.
       - Slope `b` directly measures **sampling clock offset (SFO / crystal ppm drift)**! When accumulated sample drift exceeds `±0.5` samples, advance/retard the FFT extraction pointer by `±1` sample and adjust phase reference accordingly — keeping `±100 ppm` laptop crystal mismatch locked across arbitrarily long chunks!
     - Interpolate $\hat{H}_m[k]$ linearly (magnitude + unwrapped phase) between adjacent comb pilots with exponential smoothing across symbols (`α` tuned per profile) to equalize data bins: $\hat{X}_m[k] = Y_m[k] / \hat{H}_m[k]$.
4. **Hard-Decision Gray Demapping:**
   - Vectorized NumPy nearest-neighbor demapping to bit indices → packed bytes (`bytes_to_symbols` generalized or dedicated `bits_to_bytes`).

---

## 4. Protocol v4 Framing, Crypto & Fast-Path FEC

### 4.1 Fixed v4 Packet Header (`32 B` Encoded)

```text
Raw Header (20 B, big-endian ">BBBBIIIHH"):
+---------+-------------+-------+----------+---------------+---------------+--------------+--------------+---------------+
| version | packet_type | flags | reserved | transfer_id   | seq_index     | total_chunks | body_len     | header_crc16  |
| uint8=4 | uint8 (0..4)| uint8 | uint8    | uint32 (4 B)  | uint32 (4 B)  | uint32 (4 B) | uint16 (2 B) | uint16 (2 B)  |
+---------+-------------+-------+----------+---------------+---------------+--------------+--------------+---------------+
Protected Header = RSCodec(12).encode(raw_header) -> 32 bytes (corrects up to 6 byte errors; CRC-16 rejects false decodes).
```

**Packet Types (`packet_type`):**
- `0` (`PKT_MANIFEST`): Transfer metadata (filename, uncompressed size, chunk count, SHA-256, compression mode, encryption salt & nonce). Sent before chunk 0 and repeated every superframe (`W` chunks) so resuming/late receivers can initialize.
- `1` (`PKT_DATA`): File/text data chunk `seq_index` (`0 .. total_chunks - 1`).
- `2` (`PKT_ACK`): Compact header-only (or 4 B window-ID) ACK confirming a superframe window or full transfer completion (`seq_index = window_start`, `FLAG_FINAL` for full transfer).
- `3` (`PKT_NACK_BITMAP`): Compact missing-chunk bitmap for window `[seq_index, seq_index + window_len)` — `ceil(W / 8)` bytes (only `4–8 bytes` raw for `W = 32–64`!) plus optional `window_len (uint16)`.
- `4` (`PKT_BURST_END`): Optional explicit end-of-window marker telling an ARQ receiver to immediately respond with `PKT_ACK` or `PKT_NACK_BITMAP` without waiting for a stall timer.

**Flags (`flags`):**
- `0x01` `FLAG_ENCRYPTED`
- `0x02` `FLAG_COMPRESSED` (`ZLIB_PER_CHUNK`)
- `0x04` `FLAG_FINAL` (on `PKT_ACK`: whole transfer verified & saved; on `PKT_BURST_END`: last burst of pass)

### 4.2 Manifest Payload Layout
- **Cleartext prefix (only when `FLAG_ENCRYPTED`):** `salt (16 B) || manifest_nonce (12 B)`.
- **Manifest inner record** (encrypted with `AES-256-GCM(session_key, manifest_nonce, aad=v4||tid||"MANI")` if encrypted, else + trailing `CRC32`):
  - `payload_type (1 B)`: `PAYLOAD_TEXT | PAYLOAD_FILE | PAYLOAD_CHAT`
  - `compression_mode (1 B)`: `0=NONE`, `1=ZLIB_PER_CHUNK`
  - `file_size (8 B, uint64)`: original uncompressed size in bytes
  - `raw_chunk_size (4 B, uint32)`: uncompressed bytes per chunk (final chunk may be shorter)
  - `total_chunks (4 B, uint32)`
  - `file_sha256 (32 B)`: SHA-256 of original uncompressed file
  - `filename_len (2 B, uint16)` + `filename (UTF-8, basename-sanitized)`

### 4.3 Smart Compression & Per-Chunk Authenticated Encryption (`crypto.py`)
1. **Smart Compression Probe (`should_compress_file(path_or_bytes)`):**
   - Check known incompressible magic headers (`PK\x03\x04` ZIP/DOCX/JAR, `\x1f\x8b` gzip, `\x89PNG`, `\xff\xd8\xff` JPEG, `ftyp` MP4/MOV, `\x28\xb5\x2f\xfd` zstd, `7z\xbc\xaf`, `OggS`, `ID3`/MP3, `RIFF` WebP).
   - Otherwise compress a `32 KB` sample with `zlib.compress(sample, level=6)`; enable `ZLIB_PER_CHUNK` only if compressed ratio `< 0.95`.
   - For each chunk when `ZLIB_PER_CHUNK` is active: prefix a 1-byte marker (`0x01` + compressed bytes if strictly smaller, else `0x00` + raw bytes).
2. **Per-Chunk AES-256-GCM (`SessionCipher` in `crypto.py`):**
   - Derive `session_key` **once** via `scrypt(passphrase, salt)` (`SCRYPT_N=2**14, R=8, P=1`).
   - Deterministic chunk nonce (`12 B`): `struct.pack(">III", transfer_id, chunk_index, 0x44415441)` — unique per `(session_key, chunk_index)` because `salt` is randomly generated per transfer.
   - Associated Data (`AAD`): `struct.pack(">BBII", PROTOCOL_V4, flags, transfer_id, chunk_index)` — binds chunk position and flags cryptographically.
   - **Immediate passphrase verification:** Wrong passphrase fails Manifest decryption on packet 0 rather than after receiving 10 MB.
   - **Unencrypted integrity:** When `passphrase is None`, each data chunk appends `CRC32(AAD || chunk_payload)` (4 B) so any undetected RS miscorrection is rejected before disk checkpointing.

### 4.4 Fast-Path Reed-Solomon FEC (Zero New Dependencies)
For a 10 MB transfer (~45,000 RS blocks), pure-Python `reedsolo` can become a CPU bottleneck if called naively. Add a lightweight `src/acoustic_modem/fec.py`:
- **Codec Caching:** `@functools.lru_cache` for `RSCodec(nsym)` instances (eliminates repeated generator-polynomial construction per chunk).
- **Vectorized NumPy GF(256) Syndrome Fast-Path:** Precompute `GF(256)` log/exp tables (`prim=0x11d`, matching `reedsolo` default) and evaluate the `nsym` syndromes across all balanced codewords of a chunk in one vectorized NumPy pass. For error-free blocks (all syndromes == 0), slice off parity immediately in microseconds without calling Python `reedsolo.decode()`. Fall back to `RSCodec.decode()` only for blocks with non-zero syndromes.
- **Optional `creedsolo`:** If the user happens to have Cython `creedsolo` installed, `reedsolo` uses it automatically.

---

## 5. Resumable Disk Checkpoints (`src/acoustic_modem/checkpoints.py`)

Add a crash-safe, stdlib-`sqlite3` checkpoint store under `<save_dir>/.transfers/checkpoints.db` (WAL mode, `synchronous=NORMAL`):

### 5.1 Schema
- **`transfers` table:**
  - `transfer_id INTEGER PRIMARY KEY` (`uint32`)
  - `profile TEXT`, `payload_type INTEGER`, `filename TEXT`, `file_size INTEGER`, `raw_chunk_size INTEGER`, `total_chunks INTEGER`, `file_sha256 TEXT`
  - `flags INTEGER`, `compression_mode INTEGER`, `salt BLOB`, `manifest_nonce BLOB`
  - `manifest_received INTEGER` (0/1), `created_utc TEXT`, `updated_utc TEXT`, `header_errors INTEGER`, `body_errors INTEGER`
- **`chunks` table:**
  - `transfer_id INTEGER`, `chunk_index INTEGER`, `data BLOB` (already decrypted/CRC-verified, still per-chunk compressed or raw), `PRIMARY KEY (transfer_id, chunk_index)`

### 5.2 Lifecycle & Guarantees
1. **Out-of-Order Tolerance:** Even if chunk 5 arrives before the Manifest (e.g., Manifest dropped on first burst), store raw/verified chunks or buffer pending encrypted chunks until the repeated Manifest arrives at the next superframe boundary, then validate/decrypt and commit.
2. **Instant Deduplication & Crash Recovery:** Re-launching `listen`, Web App, or TUI against the same `--save-dir` immediately recognizes partial transfers in `checkpoints.db` and resumes filling missing `chunk_index` rows.
3. **Constant-Memory Finalization:** Once `COUNT(chunks) == total_chunks` and `manifest_received == 1`:
   - Stream chunks `0 .. total_chunks - 1` via ordered cursor, decompress per-chunk if flagged, write directly into `<save_dir>/files/<timestamp>_<safe_filename>.part`, update running `hashlib.sha256()`.
   - Verify `actual_sha256 == manifest.file_sha256`, atomically `os.replace()` `.part` → final file path, record metadata in `MessageStore` (`messages.jsonl` & `messages.txt`), and delete the completed transfer rows from `checkpoints.db`.
4. **Pruning:** Auto-expire stale incomplete transfers older than configurable TTL (default `7 days`) or on manual `acoustic-modem transfers --prune`.

---

## 6. Streaming Audio / WAV I/O & Superframe ARQ

### 6.1 Constant-Memory Streaming TX & RX (`audio_io.py`, `dsp.py`)
Replace monolithic full-waveform materialization for large transfers with generator-based streaming (while preserving existing `modulate_transfer` / `read_wav` / `write_wav` APIs for small transfers & existing tests):

- **`iter_encode_v4_file(path, profile, ...)`:** Reads `raw_chunk_size` slices directly from disk using `seek`/`read` (never loads the 10–32 MB file into RAM), yielding `(chunk_index, encoded_frame_bytes)`.
- **`iter_modulate_v4(frames_iter, profile, amplitude)`:** Yields `(chunk_index, float32_waveform)` one chunk at a time (`~150–400 KB` per chunk waveform instead of `300–700 MB`!).
- **`play_audio_stream(waveform_iter, sample_rate, device, on_chunk_played)`:** Uses a single open `sounddevice.OutputStream` and writes chunk buffers sequentially with smooth backpressure.
- **`write_wav_stream(path, waveform_iter, sample_rate, on_chunk_written)`:** Streams PCM16 frames directly into `wave.open(..., "wb")`.
- **`decode_wav_stream(path, profile, passphrase, checkpoint_store, on_event)`:** Reads input WAV in bounded `2.0 s` blocks (streaming stateful polyphase resampler if sample rate differs from `48,000 Hz`) and feeds into `StreamingReceiver` — decodes a `1+ GB` WAV file in `< 50 MB` RAM!

### 6.2 `StreamingReceiver` Extension (`audio_io.py`)
- Branch seamlessly on `profile.phy`:
  - `fsk`: existing Protocol v3 state machine (100% untouched).
  - `ofdm`: `LISTENING` (chirp detect) → `OFDM_HEADER_WAIT` (fine training sync + 1 QPSK header symbol + `decode_v4_header`) → `OFDM_BODY_WAIT` (compute exact OFDM symbol count from `header.body_len`, demodulate with pilot equalizer + SFO tracking, fast-path RS decode, verify AEAD/CRC32, commit to `CheckpointStore`, emit `ReceiverEvent`).
- Emit enriched `ChunkProgress` with `bytes_received`, `total_bytes`, `throughput_bps`, and `eta_seconds`.

### 6.3 Superframe Windowed ARQ (`src/acoustic_modem/file_arq.py`)
Build a hardware-independent `FileTransferSession` state machine (mirroring `ChatSession` from Phase 7) for optional two-way reliable file transfers:
- **Windowed Flow (`W = profile.ofdm.superframe_chunks`, default `32` air / `64` cable):**
  1. Sender transmits `PKT_MANIFEST`, then chunks `[w_start .. w_end - 1]`, followed by `PKT_BURST_END(seq_index=w_start)`.
  2. Sender mutes speaker, waits `0.35 s` reverb cooldown, and listens for up to `arq_timeout_s` (e.g., `5.0 s`).
  3. Receiver immediately checks `CheckpointStore.missing_in_range(tid, w_start, w_end)`:
     - If empty → transmits compact `PKT_ACK(tid, seq_index=w_start)`.
     - If non-empty → transmits `PKT_NACK_BITMAP(tid, seq_index=w_start, bitmap=...)`.
  4. Sender retransmits **only** the missing chunks from the bitmap (up to `max_window_retries`, default `4`), then advances to the next window.
  5. After the final window, sender sends `PKT_BURST_END(FLAG_FINAL)` and performs a final cleanup pass for any remaining missing chunks across `[0 .. total_chunks)` until `PKT_ACK(FLAG_FINAL)` arrives (confirming full-file SHA-256 verification on the receiver!).
- **Simplex Fallback:** Without `--arq`, sender streams Manifest + all chunks continuously (periodically re-inserting Manifest every `W` chunks) and exits; if chunks were missed, the receiver keeps its checkpoint and the sender can re-run with `--transfer-id <hex> --chunks <missing-spec>`.

---

## 7. Application Surface Updates (CLI, Web App & TUI)

### 7.1 CLI (`src/acoustic_modem/cli.py`)
- All `--profile` choices automatically expose `ofdm-air-robust`, `ofdm-air-fast`, `ofdm-cable`.
- **`send`:**
  - Uses streaming playback (`play_audio_stream`) and `iter_encode_v4_file` for OFDM profiles.
  - Adds `--arq` (enable two-way superframe windowed ARQ, plus `--input-device` for receiving ACK/NACKs), `--max-bytes`, `--transfer-id <hex>`, `--chunks <e.g. 0,5-12>` (manual resume), and `--yes` (bypass >30 min duration confirmation prompt if non-interactive).
  - Live single-line progress meter: `[TX 42/640] 344 KB / 5.12 MB | 10.4 KB/s | ETA 07:42 | tid=A1B2C3D4`.
- **`listen`:**
  - Automatically attaches `CheckpointStore(save_dir / ".transfers")` for Protocol v4 transfers (unless `--no-save`).
  - Adds `--arq` (plus `--output-device` & `--amplitude`) to auto-transmit window ACK/NACK bitmaps back to the sender.
  - Displays live chunk progress, throughput (`KB/s`), ETA, and resumed-from-checkpoint notices.
- **`encode-wav` & `decode-wav`:**
  - Use `write_wav_stream` / `decode_wav_stream` with progress output for OFDM profiles (constant RAM even for 500 MB+ WAVs).
  - `decode-wav` supports `--save-dir` checkpointing so even partial/split WAV recordings can resume the same transfer!
- **New `transfers` subcommand:**
  - `acoustic-modem transfers [--save-dir ./inbox]` — lists incomplete resumable transfers (ID, filename, received/total chunks, `%`, missing chunk ranges copy-pasteable into `send --transfer-id ... --chunks ...`).
  - `acoustic-modem transfers --prune [--older-than-days 7]` — removes stale checkpoints.

### 7.2 Web App (`src/acoustic_modem/web/app.py` & `static/`)
- **`GET /api/profiles`:** Return `phy`, `max_transfer_bytes`, `estimated_kbps`, and `recommended_use` for each profile so the frontend dynamically updates max upload size and pre-send duration estimates.
- **`POST /api/encode-file`:** Stream uploaded file to a temporary file on disk (no `await file.read()` into RAM for 32 MB files), validate against `profile.max_transfer_bytes`, and return a FastAPI `StreamingResponse` yielding WAV header + PCM16 chunks progressively (`X-Transfer-Id`, `X-Total-Chunks`, `X-Estimated-Duration-Seconds`).
- **`POST /api/decode-wav`:** Stream uploaded WAV to a temp file and decode via `decode_wav_stream`.
- **`GET /api/transfers` & `DELETE /api/transfers/{transfer_id}`:** Expose incomplete resumable transfers in the inbox UI with missing chunk count, progress bar, and copyable resume spec.
- **`WS /ws/listen`:** Emit enriched `chunk` progress events (`bytes_received`, `total_bytes`, `kbps`, `eta_s`, `resumed`) and support optional browser-driven ARQ reply frames (`tx_audio` for ACK/NACK when ARQ toggle is enabled).
- **Frontend UI (`index.html`, `app.js`):**
  - Show profile tier badges (FSK vs. OFDM Air / Cable) and live estimated transfer duration when a file is selected.
  - Display throughput (`KB/s`), ETA, and active/resumable transfers list in the Listen & Inbox tab.

### 7.3 TUI (`src/acoustic_modem/tui.py`)
- Add `ofdm-air-robust`, `ofdm-air-fast`, `ofdm-cable` to the sidebar profile selector with bitrate labels.
- Respect `profile.max_transfer_bytes` in the **Send File** modal (`Ctrl+F`) and `/file <path>` command, showing file size + estimated transfer duration before confirming.
- Use streaming TX (`play_audio_stream`) in the background playback worker so large transfers don't freeze the TUI or spike RAM, and allow cancelling an in-progress TX cleanly (`Ctrl+X` or `/cancel`).
- Update the top telemetry bar to display throughput (`KB/s`), ETA, and active transfer ID during multi-MB transfers.
- Add `/transfers` command to inspect incomplete checkpoints directly in the message pane and support ARQ when in `Chat` / `ARQ` mode.

---

## 8. Implementation Milestones

Break Phase 9 into four incremental, independently testable milestones:

1. **Milestone 9A — Profiles & OFDM PHY (`profiles.py`, `ofdm.py`, `dsp.py`):**
   - Add `OfdmParams` + the 3 new profiles (`ofdm-air-robust`, `ofdm-air-fast`, `ofdm-cable`).
   - Implement Gray-coded QPSK / 16-QAM / 64-QAM, PRBS scrambling, CFR, training sync, comb-pilot equalizer, and SFO clock-drift tracking.
   - Verify with `tests/test_ofdm_phy.py` (clean loopback, AWGN/pink sweeps, ±100 ppm clock drift, `pyroomacoustics` 3D room sims).
2. **Milestone 9B — Protocol v4, Per-Chunk AEAD, Fast-Path FEC & Checkpoints (`fec.py`, `crypto.py`, `framing_v4.py`, `checkpoints.py`):**
   - Implement `SessionCipher`, smart compression probe, RS vectorized syndrome fast path + codec cache, Protocol v4 packet codecs, and SQLite `CheckpointStore`.
   - Verify with `tests/test_protocol_v4.py`.
3. **Milestone 9C — Streaming I/O, `StreamingReceiver` OFDM & Superframe ARQ (`audio_io.py`, `file_arq.py`):**
   - Add `iter_modulate_v4`, `play_audio_stream`, `write_wav_stream`, `decode_wav_stream`, `StreamingReceiver` OFDM path, and `FileTransferSession` windowed ARQ.
   - Verify with `tests/test_large_transfers.py` (including 5 MB+ streaming WAV round-trip and simulated burst-loss ARQ recovery).
4. **Milestone 9D — CLI, Web App, TUI & Documentation (`cli.py`, `web/`, `tui.py`, `README.md`, `testing.md`):**
   - Wire up streaming progress meters, `--arq`, `transfers` subcommand, Web streaming encode/decode + UI, and TUI large-file UX.
   - Run full test suite (`pytest -v`) verifying 100% pass rate including all 71 existing FSK/v3 tests.

---

## 9. Phase 9 Acceptance Criteria

- **OFDM Physical Layer (`tests/test_ofdm_phy.py`):**
  - Clean loopback round-trip passes for `ofdm-air-robust`, `ofdm-air-fast`, and `ofdm-cable` with zero errors.
  - Clock-drift resilience: `±100 ppm` resampling passes across multi-second bursts on all three OFDM profiles via pilot SFO tracking.
  - Noise & room simulation:
    - `ofdm-air-robust` decodes cleanly at `10 dB` AWGN and in a `pyroomacoustics` 3D room (`2.0 m`, `rt60 = 0.40 s`, `15 dB` SNR).
    - `ofdm-air-fast` decodes cleanly at `18 dB` AWGN and in a close-range `pyroomacoustics` room (`0.8 m`, `rt60 = 0.25 s`, `22 dB` SNR).
    - `ofdm-cable` decodes cleanly at `28 dB` AWGN + simulated soundcard low-pass roll-off above `20.5 kHz`.
  - Zero false positives on `5 s` of silence and pure noise across all three profiles.
- **Protocol v4, Crypto, FEC & Checkpoints (`tests/test_protocol_v4.py`):**
  - Wrong passphrase fails immediately on `PKT_MANIFEST` (chunk 0) with `DecryptionError`.
  - Smart compression skips incompressible random/ZIP payloads and compresses repetitive text payloads.
  - Vectorized GF(256) syndrome fast path matches `RSCodec.decode()` identically on clean and error-injected codewords while measurably speeding up clean decoding.
  - Crash/resume test: feed chunks `0..49`, close `CheckpointStore`, reopen a fresh `StreamingReceiver` + `CheckpointStore`, feed chunks `50..N` → file reassembles byte-for-byte with verified SHA-256.
- **Large-File End-to-End & ARQ (`tests/test_large_transfers.py`):**
  - **5 MB+ synthetic binary file** round-trips through streaming `encode-wav` → `decode-wav` on `ofdm-cable` with exact SHA-256 match and bounded peak memory (no monolithic waveform allocation).
  - **Superframe windowed ARQ:** Destroying 3 random chunks inside a window triggers a `PKT_NACK_BITMAP`, selective retransmission of only those 3 chunks, and final `PKT_ACK(FLAG_FINAL)` delivery.
  - **Profile-dependent caps:** FSK profiles still reject `> 64 KB` by default; OFDM profiles accept `>= 10 MB` (up to `32 MB` default).
  - **Full-stack integration:** CLI (`send`, `listen`, `encode-wav`, `decode-wav`, `transfers`), Web API (`POST /api/encode-file` streaming WAV, `POST /api/decode-wav`, `GET /api/transfers`), and headless TUI `Pilot` tests pass with the new OFDM profiles.
  - All `71` existing Phase 1–8 tests continue to pass untouched (`pytest -v`).
