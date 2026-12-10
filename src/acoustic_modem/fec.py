"""Fast-path Reed-Solomon FEC with cached codecs and vectorized GF(256) syndrome check."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from reedsolo import RSCodec, ReedSolomonError

# Build GF(256) log/exp tables matching reedsolo's default primitive polynomial 0x11d
_GF_PRIM = 0x11D
_GF_EXP = np.zeros(512, dtype=np.uint8)
_GF_LOG = np.zeros(256, dtype=np.int16)

_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= _GF_PRIM
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


@lru_cache(maxsize=32)
def get_rs_codec(nsym: int) -> RSCodec:
    """Return a cached `RSCodec(nsym)` instance to avoid repeated generator construction."""
    return RSCodec(nsym)


@lru_cache(maxsize=128)
def _syndrome_log_powers(block_len: int, nsym: int) -> np.ndarray:
    """Precompute `(block_len, nsym)` GF(256) exponent table for `fcr=0, gen=2`."""
    # For reedsolo default (fcr=0, generator=2):
    # S_j = sum_{i=0}^{L-1} msg[i] * (2^j)^(L - 1 - i)  for j = 0 .. nsym - 1
    exponents = np.arange(block_len - 1, -1, -1, dtype=np.int32)[:, None]
    roots = np.arange(nsym, dtype=np.int32)[None, :]
    return ((exponents * roots) % 255).astype(np.int16)


def _blocks_all_zero_syndromes(blocks: np.ndarray, nsym: int) -> np.ndarray:
    """Vectorized GF(256) syndrome check over `(n_blocks, block_len)` uint8 array.

    Returns a boolean array of shape `(n_blocks,)` where True means every syndrome
    is zero (error-free codeword).
    """
    n_blocks, block_len = blocks.shape
    if n_blocks == 0:
        return np.empty(0, dtype=bool)
    log_pow = _syndrome_log_powers(block_len, nsym)  # (L, nsym)
    # Process in moderate batches to keep peak scratch memory tiny (~1 MB)
    clean = np.empty(n_blocks, dtype=bool)
    batch = max(1, min(n_blocks, 64))
    for start in range(0, n_blocks, batch):
        sub = blocks[start : start + batch]  # (B, L)
        nz = sub != 0
        logs = _GF_LOG[sub]  # (B, L)
        # GF(256) multiplication via log/exp addition; zero bytes stay 0
        prod = np.where(
            nz[:, :, None],
            _GF_EXP[logs[:, :, None] + log_pow[None, :, :]],
            np.uint8(0),
        )
        syndromes = np.bitwise_xor.reduce(prod, axis=1)  # (B, nsym)
        clean[start : start + batch] = np.all(syndromes == 0, axis=1)
    return clean


@lru_cache(maxsize=32)
def _encoder_mul_lut(nsym: int) -> np.ndarray:
    """Precompute `(256, nsym)` GF(256) multiplication LUT for `RSCodec(nsym).gen[nsym]`."""
    codec = get_rs_codec(nsym)
    gen = np.frombuffer(bytes(codec.gen[nsym]), dtype=np.uint8)
    gen_tail = gen[1:]
    gen_nz = gen_tail != 0
    gen_log = _GF_LOG[gen_tail]

    lut = np.zeros((256, nsym), dtype=np.uint8)
    vals = np.arange(1, 256, dtype=np.uint8)
    v_log = _GF_LOG[vals][:, None]
    lut[1:] = np.where(gen_nz[None, :], _GF_EXP[v_log + gen_log[None, :]], np.uint8(0))
    return lut


def _rs_encode_batch_np(blocks: np.ndarray, nsym: int) -> bytes:
    """Vectorized GF(256) systematic RS encoder matching `RSCodec(nsym).encode()`."""
    n_blocks, k_len = blocks.shape
    if n_blocks == 0:
        return b""
    mul_lut = _encoder_mul_lut(nsym)
    rem = np.zeros((n_blocks, nsym), dtype=np.uint8)
    for i in range(k_len):
        fb = blocks[:, i] ^ rem[:, 0]
        rem[:, :-1] = rem[:, 1:]
        rem[:, -1] = 0
        rem ^= mul_lut[fb]
    return np.concatenate((blocks, rem), axis=1).tobytes()


def rs_encode_balanced(data: bytes, nsym: int) -> bytes:
    """RS-encode `data` across balanced codewords using vectorized GF(256) LUTs."""
    max_data = 255 - nsym
    n_blocks = max(1, math.ceil(len(data) / max_data))
    q, r = divmod(len(data), n_blocks)
    raw_arr = np.frombuffer(data, dtype=np.uint8)

    parts: list[bytes] = []
    split_bytes = r * (q + 1)
    if r > 0:
        parts.append(_rs_encode_batch_np(raw_arr[:split_bytes].reshape(r, q + 1), nsym))
    n_short = n_blocks - r
    if n_short > 0:
        parts.append(_rs_encode_batch_np(raw_arr[split_bytes:].reshape(n_short, q), nsym))
    return b"".join(parts)


def rs_decode_balanced(encoded: bytes, nsym: int) -> tuple[bytes, int]:
    """RS-decode balanced codewords with vectorized NumPy zero-syndrome fast path.

    Raises `ReedSolomonError` or `ValueError` if any codeword is uncorrectable.
    """
    total_len = len(encoded)
    if total_len < nsym:
        raise ValueError("Encoded body shorter than RS parity length")

    n_blocks = max(1, math.ceil(total_len / 255))
    data_len = total_len - n_blocks * nsym
    if data_len < 0:
        raise ValueError("Invalid encoded body length for RS parameters")

    q, r = divmod(data_len, n_blocks)
    # Balanced layout: first `r` blocks have length `q + 1 + nsym`, rest have `q + nsym`
    raw_arr = np.frombuffer(encoded, dtype=np.uint8)
    codec = get_rs_codec(nsym)

    out = bytearray(data_len)
    out_pos = 0
    total_errors = 0

    def _process_group(group_arr: np.ndarray, block_len: int, n_grp: int) -> None:
        nonlocal out_pos, total_errors
        if n_grp == 0:
            return
        mat = group_arr.reshape(n_grp, block_len)
        clean_mask = _blocks_all_zero_syndromes(mat, nsym)
        payload_len = block_len - nsym
        for idx in range(n_grp):
            if clean_mask[idx]:
                out[out_pos : out_pos + payload_len] = mat[idx, :payload_len].tobytes()
            else:
                decoded_chunk, _, errata_pos = codec.decode(mat[idx].tobytes())
                out[out_pos : out_pos + payload_len] = decoded_chunk
                total_errors += len(errata_pos)
            out_pos += payload_len

    len_long = q + 1 + nsym
    split_bytes = r * len_long
    if r > 0:
        _process_group(raw_arr[:split_bytes], len_long, r)
    n_short = n_blocks - r
    if n_short > 0:
        _process_group(raw_arr[split_bytes:], q + nsym, n_short)

    return bytes(out), total_errors


def rs_decode_block(block: bytes, nsym: int) -> tuple[bytes, int]:
    """Decode a single RS codeword using the zero-syndrome fast path."""
    if len(block) < nsym:
        raise ValueError("Codeword shorter than RS parity length")
    mat = np.frombuffer(block, dtype=np.uint8).reshape(1, len(block))
    if _blocks_all_zero_syndromes(mat, nsym)[0]:
        return block[:-nsym], 0
    decoded, _, errata_pos = get_rs_codec(nsym).decode(block)
    return bytes(decoded), len(errata_pos)
