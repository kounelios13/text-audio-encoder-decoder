"""Audio profile definitions for audible, ultrasonic, and OFDM transmission."""

from dataclasses import dataclass
import math
from typing import Literal

PhyType = Literal["fsk", "ofdm"]
ModulationType = Literal["2fsk", "4fsk", "mfsk", "qpsk", "16qam", "64qam"]


ConvCodeRate = Literal["none", "1/2", "2/3", "3/4"]


@dataclass(frozen=True)
class OfdmParams:
    """Physical-layer parameters for real-baseband OFDM audio profiles."""

    fft_size: int
    cp_samples: int
    active_bin_range: tuple[int, int]
    pilot_stride: int
    training_symbols: int = 2
    cfr_clip_sigma: float = 3.1
    superframe_chunks: int = 32
    inter_frame_gap_s: float = 0.04
    window_taper_samples: int = 12
    pilot_smooth_alpha: float = 0.30
    conv_code_rate: ConvCodeRate = "none"

    def __post_init__(self) -> None:
        if self.fft_size < 256 or (self.fft_size & (self.fft_size - 1)) != 0:
            raise ValueError(f"fft_size must be a power of 2 >= 256, got {self.fft_size}")
        if not (0 < self.cp_samples < self.fft_size):
            raise ValueError(
                f"cp_samples ({self.cp_samples}) must be in (0, fft_size={self.fft_size})"
            )
        k_min, k_max = self.active_bin_range
        if not (0 < k_min < k_max < self.fft_size // 2):
            raise ValueError(
                f"active_bin_range ({k_min}, {k_max}) out of range for fft_size={self.fft_size}"
            )
        if self.pilot_stride < 2:
            raise ValueError(f"pilot_stride must be >= 2, got {self.pilot_stride}")
        if (k_max - k_min) % self.pilot_stride != 0:
            raise ValueError(
                f"(k_max - k_min)={k_max - k_min} must be divisible by "
                f"pilot_stride={self.pilot_stride} so both band edges are pilots"
            )
        if self.pilot_smooth_alpha > 0.0:
            max_stride = self.fft_size / self.cp_samples
            if self.pilot_stride > max_stride + 1e-9:
                raise ValueError(
                    f"pilot_stride ({self.pilot_stride}) exceeds Nyquist limit "
                    f"fft_size / cp_samples ({max_stride:.2f}) when pilot_smooth_alpha > 0"
                )
        if self.training_symbols < 2:
            raise ValueError("training_symbols must be >= 2 for CFO/channel estimation")
        if self.cfr_clip_sigma <= 1.0:
            raise ValueError("cfr_clip_sigma must be > 1.0")
        if self.superframe_chunks < 1:
            raise ValueError("superframe_chunks must be >= 1")
        if self.conv_code_rate not in ("none", "1/2", "2/3", "3/4"):
            raise ValueError(f"Unsupported conv_code_rate: {self.conv_code_rate}")

    def coded_bit_count(self, info_bits: int) -> int:
        """Return the number of coded bits emitted by the optional K=5 inner code."""
        if info_bits <= 0:
            return 0
        if self.conv_code_rate == "none":
            return info_bits
        # K=5 convolutional code appends 4 tail zero bits
        raw_2x = (info_bits + 4) * 2
        if self.conv_code_rate == "1/2":
            return raw_2x
        if self.conv_code_rate == "2/3":
            # Puncture pattern (1, 1, 1, 0): 3 out of every 4 coded bits kept
            q, r = divmod(raw_2x, 4)
            return q * 3 + min(r, 3)
        if self.conv_code_rate == "3/4":
            # Puncture pattern (1, 1, 1, 0, 0, 1): 4 out of every 6 coded bits kept
            pat = (1, 1, 1, 0, 0, 1)
            q, r = divmod(raw_2x, 6)
            return q * 4 + sum(pat[:r])
        raise ValueError(f"Unsupported conv_code_rate: {self.conv_code_rate}")

    @property
    def symbol_samples(self) -> int:
        return self.fft_size + self.cp_samples

    @property
    def active_bins(self) -> tuple[int, ...]:
        k_min, k_max = self.active_bin_range
        return tuple(range(k_min, k_max + 1))

    @property
    def pilot_bins(self) -> tuple[int, ...]:
        k_min, k_max = self.active_bin_range
        return tuple(range(k_min, k_max + 1, self.pilot_stride))

    @property
    def data_bins(self) -> tuple[int, ...]:
        k_min, k_max = self.active_bin_range
        return tuple(
            k for k in range(k_min, k_max + 1) if (k - k_min) % self.pilot_stride != 0
        )

    @property
    def num_active_bins(self) -> int:
        k_min, k_max = self.active_bin_range
        return k_max - k_min + 1

    @property
    def num_pilots(self) -> int:
        k_min, k_max = self.active_bin_range
        return (k_max - k_min) // self.pilot_stride + 1

    @property
    def num_data_subcarriers(self) -> int:
        return self.num_active_bins - self.num_pilots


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
    phy: PhyType = "fsk"
    protocol_version: int = 3
    max_transfer_bytes: int = 65_536
    chunk_payload_bytes: int = 191
    ofdm: OfdmParams | None = None

    def __post_init__(self) -> None:
        if self.phy == "ofdm":
            if self.ofdm is None:
                raise ValueError(f"OFDM profile '{self.name}' requires OfdmParams")
            if self.modulation not in ("qpsk", "16qam", "64qam"):
                raise ValueError(
                    f"OFDM profile '{self.name}' requires qpsk/16qam/64qam modulation, "
                    f"got {self.modulation}"
                )
            if self.bits_per_symbol % 8 != 0:
                raise ValueError(
                    f"OFDM bits_per_symbol ({self.bits_per_symbol}) must be a multiple of 8"
                )
            if self.ofdm.num_data_subcarriers * 2 < 32 * 8:
                raise ValueError(
                    f"OFDM profile '{self.name}' needs >= 128 data subcarriers for 32-byte QPSK header"
                )
        elif self.phy == "fsk":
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
                raise ValueError(f"Unsupported FSK modulation: {self.modulation}")
        else:
            raise ValueError(f"Unsupported phy: {self.phy}")

        if self.rs_body_nsym <= 0 or self.rs_body_nsym % 2 != 0:
            raise ValueError("rs_body_nsym must be a positive even integer")
        if self.interleave_depth < 1:
            raise ValueError("interleave_depth must be >= 1")
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if self.max_transfer_bytes < 1:
            raise ValueError("max_transfer_bytes must be >= 1")
        if self.chunk_payload_bytes < 1:
            raise ValueError("chunk_payload_bytes must be >= 1")

    @property
    def bits_per_subcarrier(self) -> int:
        if self.modulation == "qpsk":
            return 2
        if self.modulation == "16qam":
            return 4
        if self.modulation == "64qam":
            return 6
        return self.bits_per_symbol

    @property
    def bits_per_symbol(self) -> int:
        if self.phy == "ofdm":
            assert self.ofdm is not None
            return self.ofdm.num_data_subcarriers * self.bits_per_subcarrier
        if self.modulation == "2fsk":
            return 1
        if self.modulation == "4fsk":
            return 2
        tones_per_band = len(self.frequencies[0])
        return len(self.frequencies) * int(round(math.log2(tones_per_band)))

    @property
    def bytes_per_ofdm_symbol(self) -> int:
        if self.phy != "ofdm":
            raise ValueError("bytes_per_ofdm_symbol is only defined for OFDM profiles")
        return self.bits_per_symbol // 8

    @property
    def bits_per_subband(self) -> int:
        if self.modulation != "mfsk":
            return self.bits_per_symbol
        return int(round(math.log2(len(self.frequencies[0]))))

    @property
    def total_symbol_duration_s(self) -> float:
        if self.phy == "ofdm" and self.ofdm is not None:
            return self.ofdm.symbol_samples / self.sample_rate
        return self.symbol_duration_s + self.guard_duration_s

    @property
    def effective_chunk_size(self) -> int:
        if self.phy == "ofdm":
            return self.chunk_payload_bytes
        if self.chunk_size is not None:
            return self.chunk_size
        return min(191, 255 - self.rs_body_nsym)

    def symbols_for_bytes(self, byte_count: int) -> int:
        """Return the number of symbols required to carry `byte_count` bytes."""
        if byte_count <= 0:
            return 0
        total_bits = byte_count * 8
        if self.phy == "ofdm" and self.ofdm is not None:
            total_bits = self.ofdm.coded_bit_count(total_bits)
        return math.ceil(total_bits / self.bits_per_symbol)

    def estimate_transfer_duration_s(
        self, payload_bytes: int, repeat: int = 1
    ) -> float:
        """Estimate total audio duration (seconds) for an incompressible payload."""
        if payload_bytes <= 0:
            return 0.0
        if self.phy == "ofdm" and self.ofdm is not None:
            chunk_sz = self.chunk_payload_bytes
            n_chunks = max(1, math.ceil(payload_bytes / chunk_sz))
            max_data_per_rs = 255 - self.rs_body_nsym
            sym_dur = self.ofdm.symbol_samples / self.sample_rate
            fixed_overhead_s = (
                self.lead_silence_s
                + self.chirp_duration_s
                + self.chirp_guard_s
                + (self.ofdm.training_symbols + 1) * sym_dur  # training + 1 QPSK header
                + self.trail_silence_s
            )

            def _frame_dur(plain_len: int) -> float:
                n_rs = max(1, math.ceil(plain_len / max_data_per_rs))
                enc_body = plain_len + n_rs * self.rs_body_nsym
                body_syms = self.symbols_for_bytes(enc_body)
                return fixed_overhead_s + body_syms * sym_dur

            full_chunks = payload_bytes // chunk_sz
            rem_bytes = payload_bytes % chunk_sz
            # Per-chunk 4 B CRC32 overhead
            total_s = full_chunks * _frame_dur(chunk_sz + 4)
            if rem_bytes > 0:
                total_s += _frame_dur(rem_bytes + 4)

            # Periodic Manifest frames (1 upfront + 1 per superframe)
            n_manifests = max(1, math.ceil(n_chunks / self.ofdm.superframe_chunks))
            total_s += n_manifests * _frame_dur(80)

            total_frames = (n_chunks + n_manifests) * max(1, repeat)
            gap = self.ofdm.inter_frame_gap_s
            return total_s * max(1, repeat) + max(0, total_frames - 1) * gap

        # Protocol v3 (FSK / MFSK): Envelope overhead (~40 B) + CRC32 (4 B)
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
        sample_bytes = 1_000_000 if self.phy == "ofdm" else 10_000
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
    "ofdm-air-robust": AudioProfile(
        name="ofdm-air-robust",
        sample_rate=48000,
        modulation="qpsk",
        frequencies=(),
        bandpass_hz=(400.0, 12000.0),
        chirp_hz=(550.0, 11400.0),
        chirp_duration_s=0.08,
        chirp_guard_s=0.045,
        symbol_duration_s=4096 / 48000,
        guard_duration_s=1536 / 48000,
        fade_duration_s=0.002,
        rs_body_nsym=32,
        interleave_depth=16,
        chunk_size=2048,
        lead_silence_s=0.02,
        trail_silence_s=0.02,
        inter_chunk_silence_s=0.06,
        ack_timeout_s=6.0,
        description="OFDM QPSK + Viterbi 1/2 (~5.4 kbps), noisy rooms 1-3 m, up to 32 MB",
        phy="ofdm",
        protocol_version=4,
        max_transfer_bytes=32 * 1024 * 1024,
        chunk_payload_bytes=2048,
        ofdm=OfdmParams(
            fft_size=4096,
            cp_samples=1536,
            active_bin_range=(44, 972),
            pilot_stride=8,
            training_symbols=2,
            cfr_clip_sigma=3.1,
            superframe_chunks=32,
            inter_frame_gap_s=0.06,
            window_taper_samples=16,
            pilot_smooth_alpha=0.0,
            conv_code_rate="1/2",
        ),
    ),
    "ofdm-air-fast": AudioProfile(
        name="ofdm-air-fast",
        sample_rate=48000,
        modulation="16qam",
        frequencies=(),
        bandpass_hz=(500.0, 15600.0),
        chirp_hz=(650.0, 14800.0),
        chirp_duration_s=0.06,
        chirp_guard_s=0.035,
        symbol_duration_s=4096 / 48000,
        guard_duration_s=1536 / 48000,
        fade_duration_s=0.002,
        rs_body_nsym=32,
        interleave_depth=12,
        chunk_size=4096,
        lead_silence_s=0.015,
        trail_silence_s=0.015,
        inter_chunk_silence_s=0.04,
        ack_timeout_s=5.0,
        description="OFDM 16-QAM + Viterbi 2/3 (~18.8 kbps), close-range 0.3-1 m, up to 32 MB",
        phy="ofdm",
        protocol_version=4,
        max_transfer_bytes=32 * 1024 * 1024,
        chunk_payload_bytes=4096,
        ofdm=OfdmParams(
            fft_size=4096,
            cp_samples=1536,
            active_bin_range=(52, 1284),
            pilot_stride=8,
            training_symbols=2,
            cfr_clip_sigma=3.1,
            superframe_chunks=32,
            inter_frame_gap_s=0.04,
            window_taper_samples=16,
            pilot_smooth_alpha=0.0,
            conv_code_rate="2/3",
        ),
    ),
    "ofdm-cable": AudioProfile(
        name="ofdm-cable",
        sample_rate=48000,
        modulation="64qam",
        frequencies=(),
        bandpass_hz=(400.0, 20600.0),
        chirp_hz=(600.0, 19800.0),
        chirp_duration_s=0.05,
        chirp_guard_s=0.010,
        symbol_duration_s=1024 / 48000,
        guard_duration_s=64 / 48000,
        fade_duration_s=0.001,
        rs_body_nsym=16,
        interleave_depth=8,
        chunk_size=8192,
        lead_silence_s=0.005,
        trail_silence_s=0.005,
        inter_chunk_silence_s=0.02,
        ack_timeout_s=4.0,
        description="OFDM 64-QAM (~75+ kbps), AUX cable / loopback / WAV, up to 32 MB",
        phy="ofdm",
        protocol_version=4,
        max_transfer_bytes=32 * 1024 * 1024,
        chunk_payload_bytes=8192,
        ofdm=OfdmParams(
            fft_size=1024,
            cp_samples=64,
            active_bin_range=(12, 428),
            pilot_stride=8,
            training_symbols=2,
            cfr_clip_sigma=3.6,
            superframe_chunks=64,
            inter_frame_gap_s=0.02,
            window_taper_samples=8,
            pilot_smooth_alpha=0.35,
            conv_code_rate="none",
        ),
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
