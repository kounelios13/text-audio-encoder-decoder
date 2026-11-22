
import argparse
import math
import struct
import wave
from pathlib import Path

# =========================================================
# Configuration
# =========================================================

SAMPLE_RATE = 44100
BIT_DURATION = 0.05       # 50 ms per bit
FREQ_ZERO = 1200
FREQ_ONE = 2200
AMPLITUDE = 0.65

PREAMBLE = bytes([0xAA, 0xAA, 0xAA, 0xAA])
SYNC = bytes([0xD3, 0x91])

# =========================================================
# Utility functions
# =========================================================

def bytes_to_bits(data: bytes):
    """Convert bytes to MSB-first bit sequence."""
    bits = []

    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1

)

    return bits


def bits_to_bytes(bits):
    """Convert bits to bytes."""
    if len(bits) % 8 != 0:
        raise ValueError("Bit count must be divisible by 8")

    result = bytearray()

    for i in range(0, len(bits), 8):
        value = 0

        for bit in bits[i:i + 8]:
            value = (value << 1) | bit

        result.append(value)

    return bytes(result)


def crc32(data: bytes) -> int:
    """CRC32 checksum."""
    import zlib
    return zlib.crc32(data) & 0xFFFFFFFF


# =========================================================
# Encoding
# =========================================================

def encode_message(text: str) -> bytes:
    payload = text.encode("utf-8")

    if len(payload) > 65535:
        raise ValueError("Message too large")

    length = struct.pack(">H", len(payload))
    checksum = struct.pack(">I", crc32(payload))

    frame = PREAMBLE + SYNC + length + payload + checksum

    return frame


def generate_tone(bit: int, duration: float):
    """Generate a tone for a single bit."""

    frequency = FREQ_ONE if bit else FREQ_ZERO
    sample_count = int(SAMPLE_RATE * duration)

    samples = []

    for i in range(sample_count):
        t = i / SAMPLE_RATE

        # Slight fade at both ends to reduce clicks
        fade_length = int(SAMPLE_RATE * 0.005)

        fade = 1.0

        if i < fade_length:
            fade = i / fade_length

        elif i >= sample_count - fade_length:
            fade = (sample_count - i) / fade_length

        value = AMPLITUDE * fade * math.sin(
            2 * math.pi * frequency * t
        )

        samples.append(int(value * 32767))

    return samples


def encode_audio(text: str, output_file: str):
    """Convert text into a WAV audio file."""

    frame = encode_message(text)
    bits = bytes_to_bits(frame)

    samples = []

    # Silence at the beginning helps synchronization
    samples.extend([0] * int(SAMPLE_RATE * 0.2))

    # Encode bits
    for bit in bits:
        samples.extend(generate_tone(bit, BIT_DURATION))

    # Silence at the end
    samples.extend([0] * int(SAMPLE_RATE * 0.2))

    with wave.open(output_file, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)

        audio_data = struct.pack(
            "<" + "h" * len(samples),
            *samples
        )

        wav.writeframes(audio_data)

    print(f"Audio generated: {output_file}")
    print(f"Payload size: {len(text.encode('utf-8'))} bytes")
    print(f"Transmission time: {len(bits) * BIT_DURATION:.2f} seconds")


# =========================================================
# Audio decoding
# =========================================================

def read_wav(filename):
    """Read mono 16-bit PCM WAV."""

    with wave.open(filename, "rb") as wav:

        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()

        if sample_width != 2:
            raise ValueError("Only 16-bit PCM WAV is supported")

        raw = wav.readframes(frame_count)

    samples = struct.unpack("<" + "h" * (len(raw) // 2), raw)

    # Convert stereo to mono if necessary
    if channels == 2:
        samples = tuple(
            (samples[i] + samples[i + 1]) // 2
            for i in range(0, len(samples), 2)
        )

    return samples, sample_rate


def detect_signal_start(samples, threshold=1000):
    """Find the beginning of the audio signal."""

    for i, sample in enumerate(samples):
        if abs(sample) > threshold:
            return i

    raise ValueError("No signal detected")


def frequency_energy(samples, frequency, sample_rate):
    """
    Measure the energy of a specific frequency using
    a Goertzel-like correlation method.
    """

    n = len(samples)

    if n == 0:
        return 0

    omega = 2 * math.pi * frequency / sample_rate

    cos_omega = math.cos(omega)
    sin_omega = math.sin(omega)

    real = 0.0
    imag = 0.0

    for i, sample in enumerate(samples):
        angle = omega * i

        real += sample * math.cos(angle)
        imag += sample * math.sin(angle)

    return real * real + imag * imag


def decode_bit(samples, sample_rate):
    """Determine whether a window contains 0 or 1."""

    zero_energy = frequency_energy(
        samples, FREQ_ZERO, sample_rate
    )

    one_energy = frequency_energy(
        samples, FREQ_ONE, sample_rate
    )

    return 1 if one_energy > zero_energy else 0


def decode_bits(samples, sample_rate):
    """Extract bits from the audio signal."""

    bit_samples = int(sample_rate * BIT_DURATION)

    start = detect_signal_start(samples)

    bits = []

    position = start

    while position + bit_samples <= len(samples):

        window = samples[position:position + bit_samples]

        bit = decode_bit(window, sample_rate)

        bits.append(bit)

        position += bit_samples

    return bits


# =========================================================
# Frame parsing
# =========================================================

def find_pattern(bits, pattern):
    """Find a bit pattern in a bit sequence."""

    pattern_bits = bytes_to_bits(pattern)

    for i in range(len(bits) - len(pattern_bits) + 1):

        if bits[i:i + len(pattern_bits)] == pattern_bits:
            return i

    return -1


def decode_message(bits):
    """Decode bits into a UTF-8 text message."""

    preamble_bits = bytes_to_bits(PREAMBLE)
    sync_bits = bytes_to_bits(SYNC)

    pattern = preamble_bits + sync_bits

    position = -1

    # Locate frame header
    for i in range(len(bits) - len(pattern) + 1):

        if bits[i:i + len(pattern)] == pattern:
            position = i + len(pattern)
            break

    if position == -1:
        raise ValueError("Synchronization pattern not found")

    # Read message length
    length_bits = bits[position:position + 16]

    if len(length_bits) != 16:
        raise ValueError("Incomplete message header")

    length_bytes = bits_to_bytes(length_bits)

    payload_length = struct.unpack(">H", length_bytes)[0]

    position += 16

    # Read payload
    payload_bit_count = payload_length * 8

    payload_bits = bits[
        position:position + payload_bit_count
    ]

    if len(payload_bits) != payload_bit_count:
        raise ValueError("Incomplete payload")

    payload = bits_to_bytes(payload_bits)

    position += payload_bit_count

    # Read CRC32
    crc_bits = bits[position:position + 32]

    if len(crc_bits) != 32:
        raise ValueError("Incomplete CRC")

    received_crc = struct.unpack(
        ">I", bits_to_bytes(crc_bits)
    )[0]

    calculated_crc = crc32(payload)

    if received_crc != calculated_crc:
        raise ValueError(
            f"CRC mismatch! Received {received_crc:08X}, "
            f"calculated {calculated_crc:08X}"
        )

    return payload.decode("utf-8")


# =========================================================
# CLI
# =========================================================


def main():

    parser = argparse.ArgumentParser(
        description="Text-to-audio communication modem"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # Encode string
    encode_parser = subparsers.add_parser("encode")

    encode_parser.add_argument(
        "text",
        help="Text to encode"
    )

    encode_parser.add_argument(
        "-o",
        "--output",
        default="message.wav"
    )

    # Encode text file
    encode_file_parser = subparsers.add_parser("encode-file")

    encode_file_parser.add_argument(
        "input",
        help="Input text file"
    )

    encode_file_parser.add_argument(
        "-o",
        "--output",
        default="message.wav"
    )

    # Decode audio
    decode_parser = subparsers.add_parser("decode")

    decode_parser.add_argument(
        "audio",
        help="Input WAV file"
    )

    decode_parser.add_argument(
        "-o",
        "--output",
        default="decoded.txt"
    )

    args = parser.parse_args()

    if args.command == "encode":

        encode_audio(args.text, args.output)

    elif args.command == "encode-file":

        input_file = Path(args.input)

        if not input_file.exists():
            raise FileNotFoundError(
                f"File not found: {input_file}"
            )

        # Read the entire file as UTF-8
        text = input_file.read_text(encoding="utf-8")

        encode_audio(text, args.output)

        print(f"Encoded file: {input_file}")

    elif args.command == "decode":

        samples, sample_rate = read_wav(args.audio)

        bits = decode_bits(samples, sample_rate)

        text = decode_message(bits)

        output_file = Path(args.output)

        output_file.write_text(
            text,
            encoding="utf-8"
        )

        print(f"Decoded text saved to: {output_file}")


if __name__ == "__main__":
    main()