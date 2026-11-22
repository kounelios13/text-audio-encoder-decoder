"""Audio profile definitions for audible and ultrasonic transmission."""

from dataclasses import dataclass
from typing import Literal

ModulationType = Literal["2fsk", "4fsk"]


@dataclass(frozen=True)
class AudioProfile:
    """Configuration for a modulation, frequency band, and FEC profile."""

    name: str
    sample_rate: int
    modulation: ModulationType
    frequencies: tuple[float, ...]
    bandpass_hz: tuple[float, float]
    chirp_hz: tuple[float, float]
    chirp_duration_s: float
    chirp_guard_s: float
    symbol_duration_s: float
    guard_duration_s: float
    fade_duration_s: float
    rs_body_nsym: int
    interleave_depth: int

    def __post_init__(self) -> None:
        expected_tones = 2 if self.modulation == "2fsk" else 4
        if len(self.frequencies) != expected_tones:
            raise ValueError(
                f"Profile '{self.name}' ({self.modulation}) requires "
                f"{expected_tones} frequencies, got {len(self.frequencies)}"
            )
        if self.rs_body_nsym <= 0 or self.rs_body_nsym % 2 != 0:
            raise ValueError("rs_body_nsym must be a positive even integer")
        if self.interleave_depth < 1:
            raise ValueError("interleave_depth must be >= 1")

    @property
    def bits_per_symbol(self) -> int:
        return 1 if self.modulation == "2fsk" else 2

    @property
    def total_symbol_duration_s(self) -> float:
        return self.symbol_duration_s + self.guard_duration_s


DEFAULT_PROFILE = "audible-robust"

PROFILES: dict[str, AudioProfile] = {
    "audible-robust": AudioProfile(
        name="audible-robust",
        sample_rate=48000,
        modulation="4fsk",
        frequencies=(1200.0, 1800.0, 2400.0, 3000.0),
        bandpass_hz=(1000.0, 3200.0),
        chirp_hz=(1100.0, 3100.0),
        chirp_duration_s=0.25,
        chirp_guard_s=0.05,
        symbol_duration_s=0.06,
        guard_duration_s=0.02,
        fade_duration_s=0.005,
        rs_body_nsym=64,
        interleave_depth=8,
    ),
    "audible-fast": AudioProfile(
        name="audible-fast",
        sample_rate=48000,
        modulation="4fsk",
        frequencies=(1500.0, 2500.0, 3500.0, 4500.0),
        bandpass_hz=(1300.0, 4700.0),
        chirp_hz=(1400.0, 4600.0),
        chirp_duration_s=0.20,
        chirp_guard_s=0.04,
        symbol_duration_s=0.03,
        guard_duration_s=0.01,
        fade_duration_s=0.003,
        rs_body_nsym=32,
        interleave_depth=4,
    ),
    "ultrasonic": AudioProfile(
        name="ultrasonic",
        sample_rate=48000,
        modulation="2fsk",
        frequencies=(17500.0, 19000.0),
        bandpass_hz=(17000.0, 19500.0),
        chirp_hz=(17200.0, 19300.0),
        chirp_duration_s=0.25,
        chirp_guard_s=0.05,
        symbol_duration_s=0.06,
        guard_duration_s=0.02,
        fade_duration_s=0.005,
        rs_body_nsym=64,
        interleave_depth=8,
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
