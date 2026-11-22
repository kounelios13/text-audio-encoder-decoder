# Text-to-Audio Encoder & Decoder

A lightweight Python CLI tool that encodes UTF-8 text into WAV audio using Binary Frequency-Shift Keying (BFSK) and decodes it back into text. Uses only the Python standard library.

## Features

- **Zero dependencies** — built entirely with Python's standard library (`wave`, `struct`, `math`, `zlib`, `argparse`, `pathlib`).
- **BFSK modulation** — represents binary `0` and `1` with two distinct sine wave frequencies with soft fades to minimize audio clicks.
- **Framed protocol with CRC32** — includes a preamble, sync word, payload length, and CRC32 checksum to detect corruption.
- **Mono & stereo WAV decoding** — supports 16-bit PCM WAV files (stereo input is automatically mixed to mono).

## Requirements

- Python 3.6+

## Usage

### Encode text directly

```bash
python main.py encode "Hello, world!" -o message.wav
```

- `-o`, `--output`: Output WAV file path (default: `message.wav`).

### Encode a text file

```bash
python main.py encode-file sample.txt -o sample.wav
```

- `-o`, `--output`: Output WAV file path (default: `message.wav`).

### Decode a WAV file

```bash
python main.py decode sample.wav -o decoded.txt
```

- `-o`, `--output`: Output text file path (default: `decoded.txt`).

## How It Works

### Audio Parameters

| Parameter | Value |
| --- | --- |
| Sample Rate | `44100 Hz` (16-bit mono PCM WAV) |
| Bit `0` Frequency | `1200 Hz` |
| Bit `1` Frequency | `2200 Hz` |
| Bit Duration | `50 ms` (`20 bps`) |
| Fade-in / Fade-out | `5 ms` per bit |
| Leading / Trailing Silence | `200 ms` |

### Frame Structure

Bytes are transmitted MSB-first with big-endian multi-byte fields:

```text
+----------------+------------+----------+-----------------+------------+
| Preamble (4 B) | Sync (2 B) | Len (2 B)| Payload (UTF-8) | CRC32 (4 B)|
| 0xAA AA AA AA  | 0xD3 91    | uint16   | 0..65535 bytes  | uint32     |
+----------------+------------+----------+-----------------+------------+
```

### Decoding Process

1. Reads the 16-bit PCM WAV file (converting stereo to mono if needed).
2. Detects the start of the signal where sample amplitude exceeds a threshold (`1000`).
3. Splits the audio into `50 ms` bit windows and compares the signal energy at `1200 Hz` vs `2200 Hz` using frequency correlation.
4. Locates the `Preamble + Sync` bit pattern, extracts the payload length and UTF-8 bytes, and verifies the CRC32 checksum before saving the output.
