"""Audio profile definitions for audible and ultrasonic transmission."""

from dataclasses import dataclass
import math
from typing import Literal

ModulationType = Literal["2fsk", "4fsk", "mfsk"]


def _build_mfsk_subbands(
    num_subbands: int,
    tones_per_subband: int,
    start_hz: float,
    spacing_hz: float,
) -> tuple[tuple[float, ...], ...]:
    """Generate non-overlapping orthogonal frequency sub-bands for parallel MFSK."""
    bands: list[tuple[float, ...]] = []
    idx = 0
    for _ in range(num_subbands):
        band = tuple(start_hz + (idx + t) * spacing_hz for t in range(tones_per_subband))
        bands.append(band)
        idx += tones_per_subband
    return tuple(bands)


@dataclass(frozen=True)
class AudioProfile:
    """Configuration for a modulation, frequency band, and FEC profile."""

    name: str
    sample_rate: int
    modulation: ModulationType
    frequencies: tuple[tuple[float, ...], ...]
    bandpass_hz: tuple[float, float]
    chirp_hz: tuple[float, float]
    chirp_duration_s: float
    chirp_guard_s: float
    symbol_duration_s: float
    guard_duration_s: float
    fade_duration_s: float
    rs_body_nsym: int
    interleave_depth: int
    chunk_size: int | None = None
    lead_silence_s: float = 0.10
    trail_silence_s: float = 0.10
    inter_chunk_silence_s: float = 0.30
    ack_timeout_s: float = 24.0
    freq_spacing_hz: float | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.modulation in ("2fsk", "4fsk"):
            expected_tones = 2 if self.modulation == "2fsk" else 4
            if len(self.frequencies) != expected_tones:
                raise ValueError(
                    f"Profile '{self.name}' ({self.modulation}) requires "
                    f"{expected_tones} symbol tone sets, got {len(self.frequencies)}"
                )
            if any(len(tones) == 0 for tones in self.frequencies):
                raise ValueError("Each symbol must define at least one frequency")
        elif self.modulation == "mfsk":
            if len(self.frequencies) == 0:
                raise ValueError("MFSK profile must define at least one sub-band")
            tones_per_band = len(self.frequencies[0])
            if tones_per_band < 2 or (tones_per_band & (tones_per_band - 1)) != 0:
                raise ValueError(
                    f"MFSK tones per sub-band must be a power of 2 >= 2, got {tones_per_band}"
                )
            if any(len(band) != tones_per_band for band in self.frequencies):
                raise ValueError("All MFSK sub-bands must have the same number of tones")
            if self.bits_per_symbol % 8 != 0:
                raise ValueError(
                    f"MFSK bits_per_symbol ({self.bits_per_symbol}) must be a multiple of 8"
                )
            bytes_per_sym = self.bits_per_symbol // 8
            if 18 % bytes_per_sym != 0:
                raise ValueError(
                    f"MFSK bytes_per_symbol ({bytes_per_sym}) must divide 18-byte header"
                )
        else:
            raise ValueError(f"Unsupported modulation: {self.modulation}")

        if self.rs_body_nsym <= 0 or self.rs_body_nsym % 2 != 0:
            raise ValueError("rs_body_nsym must be a positive even integer")
        if self.interleave_depth < 1:
            raise ValueError("interleave_depth must be >= 1")
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")

    @property
    def bits_per_symbol(self) -> int:
        if self.modulation == "2fsk":
            return 1
        if self.modulation == "4fsk":
            return 2
        tones_per_band = len(self.frequencies[0])
        return len(self.frequencies) * int(round(math.log2(tones_per_band)))

    @property
    def bits_per_subband(self) -> int:
        if self.modulation != "mfsk":
            return self.bits_per_symbol
        return int(round(math.log2(len(self.frequencies[0]))))

    @property
    def total_symbol_duration_s(self) -> float:
        return self.symbol_duration_s + self.guard_duration_s

    @property
    def effective_chunk_size(self) -> int:
        if self.chunk_size is not None:
            return self.chunk_size
        return min(191, 255 - self.rs_body_nsym)

    def symbols_for_bytes(self, byte_count: int) -> int:
        """Return the number of symbols required to carry `byte_count` bytes."""
        if byte_count <= 0:
            return 0
        return math.ceil((byte_count * 8) / self.bits_per_symbol)

    def estimate_transfer_duration_s(
        self, payload_bytes: int, repeat: int = 1
    ) -> float:
        """Estimate total audio duration (seconds) for an incompressible payload."""
        if payload_bytes <= 0:
            return 0.0
        # Envelope overhead (~40 B) + CRC32 (4 B)
        stream_bytes = payload_bytes + 44
        chunk_sz = self.effective_chunk_size
        n_chunks = max(1, math.ceil(stream_bytes / chunk_sz))
        max_data_per_rs = 255 - self.rs_body_nsym

        total_s = 0.0
        remaining = stream_bytes
        for _ in range(n_chunks):
            c_len = min(chunk_sz, remaining)
            remaining -= c_len
            n_rs_blocks = max(1, math.ceil(c_len / max_data_per_rs))
            encoded_body = c_len + n_rs_blocks * self.rs_body_nsym
            frame_syms = self.symbols_for_bytes(18) + self.symbols_for_bytes(encoded_body)
            frame_s = (
                self.lead_silence_s
                + self.chirp_duration_s
                + self.chirp_guard_s
                + frame_syms * self.total_symbol_duration_s
                + self.trail_silence_s
            )
            total_s += frame_s

        total_frames = n_chunks * max(1, repeat)
        return total_s * max(1, repeat) + max(0, total_frames - 1) * self.inter_chunk_silence_s

    @property
    def estimated_throughput_bps(self) -> float:
        """Approximate sustained payload throughput in bytes/sec (large incompressible file)."""
        sample_bytes = 10_000
        dur = self.estimate_transfer_duration_s(sample_bytes)
        return sample_bytes / dur if dur > 0 else 0.0


DEFAULT_PROFILE = "audible-robust"

PROFILES: dict[str, AudioProfile] = {
    "audible-robust": AudioProfile(
        name="audible-robust",
        sample_rate=48000,
        modulation="4fsk",
        # Dual-tone frequency diversity (1100 Hz split) defeats room multipath notches
        frequencies=(
            (1150.0, 2250.0),
            (1400.0, 2500.0),
            (1650.0, 2750.0),
            (1900.0, 3000.0),
        ),
        bandpass_hz=(1000.0, 3200.0),
        chirp_hz=(1100.0, 3100.0),
        chirp_duration_s=0.25,
        chirp_guard_s=0.05,
        symbol_duration_s=0.06,
        guard_duration_s=0.02,
        fade_duration_s=0.005,
        rs_body_nsym=64,
        interleave_depth=8,
        ack_timeout_s=24.0,
        description="Noisy rooms, 2-5+ m",
    ),
    "audible-fast": AudioProfile(
        name="audible-fast",
        sample_rate=48000,
        modulation="4fsk",
        frequencies=(
            (1500.0, 3000.0),
            (1850.0, 3350.0),
            (2200.0, 3700.0),
            (2550.0, 4050.0),
        ),
        bandpass_hz=(1300.0, 4700.0),
        chirp_hz=(1400.0, 4600.0),
        chirp_duration_s=0.20,
        chirp_guard_s=0.04,
        symbol_duration_s=0.03,
        guard_duration_s=0.01,
        fade_duration_s=0.003,
        rs_body_nsym=32,
        interleave_depth=4,
        ack_timeout_s=14.0,
        description="Quiet / close range (legacy 4-FSK)",
    ),
    "audible-turbo": AudioProfile(
        name="audible-turbo",
        sample_rate=48000,
        modulation="mfsk",
        # 6 parallel 16-FSK sub-bands (3 bytes/symbol), exact 60 Hz orthogonal grid (1200-6900 Hz)
        frequencies=_build_mfsk_subbands(
            num_subbands=6,
            tones_per_subband=16,
            start_hz=1200.0,
            spacing_hz=60.0,
        ),
        bandpass_hz=(1000.0, 7200.0),
        chirp_hz=(1200.0, 6800.0),
        chirp_duration_s=0.16,
        chirp_guard_s=0.04,
        symbol_duration_s=0.026,
        guard_duration_s=0.014,
        fade_duration_s=0.002,
        rs_body_nsym=64,
        interleave_depth=8,
        chunk_size=382,  # 2 RS codewords (2 * 191 B)
        lead_silence_s=0.05,
        trail_silence_s=0.05,
        inter_chunk_silence_s=0.10,
        ack_timeout_s=8.0,
        freq_spacing_hz=60.0,
        description="Fast multi-tone MFSK (~51 B/s), normal rooms 1-2 m",
    ),
    "audible-ultra": AudioProfile(
        name="audible-ultra",
        sample_rate=48000,
        modulation="mfsk",
        # 12 parallel 16-FSK sub-bands (6 bytes/symbol), exact 62.5 Hz orthogonal grid (1000-12937.5 Hz)
        frequencies=_build_mfsk_subbands(
            num_subbands=12,
            tones_per_subband=16,
            start_hz=1000.0,
            spacing_hz=62.5,
        ),
        bandpass_hz=(800.0, 13200.0),
        chirp_hz=(1000.0, 12000.0),
        chirp_duration_s=0.12,
        chirp_guard_s=0.03,
        symbol_duration_s=0.020,
        guard_duration_s=0.004,
        fade_duration_s=0.001,
        rs_body_nsym=24,
        interleave_depth=8,
        chunk_size=924,  # 4 RS codewords (4 * 231 B)
        lead_silence_s=0.05,
        trail_silence_s=0.05,
        inter_chunk_silence_s=0.08,
        ack_timeout_s=6.0,
        freq_spacing_hz=62.5,
        description="Ultra-fast multi-tone MFSK (~205 B/s), close/quiet or WAV",
    ),
    "ultrasonic": AudioProfile(
        name="ultrasonic",
        sample_rate=48000,
        modulation="2fsk",
        frequencies=(
            (17400.0, 18400.0),
            (17900.0, 18900.0),
        ),
        bandpass_hz=(17000.0, 19500.0),
        chirp_hz=(17200.0, 19300.0),
        chirp_duration_s=0.25,
        chirp_guard_s=0.05,
        symbol_duration_s=0.06,
        guard_duration_s=0.02,
        fade_duration_s=0.005,
        rs_body_nsym=64,
        interleave_depth=8,
        ack_timeout_s=24.0,
        description="Near-inaudible, short range",
    ),
}


def get_profile(name: str) -> AudioProfile:
    """Look up an audio profile by name."""
    try:
        return PROFILES[name]
    except KeyError as exc:
        available = ", ".join(sorted(PROFILES))
        raise ValueError(
            f"Unknown profile '{name}'. Available profiles: {available}"
        ) from exc
