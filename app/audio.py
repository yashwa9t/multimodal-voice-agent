"""Small audio helpers (PCM conversion, resampling, WAV encode/strip)."""
from __future__ import annotations

import io
import struct
import wave

import numpy as np


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16(x: np.ndarray) -> bytes:
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype("<i2").tobytes()


def pcm_duration_ms(pcm: bytes, sample_rate: int) -> float:
    return len(pcm) / 2 / sample_rate * 1000.0


def resample(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample with a windowed-sinc low-pass (anti-aliasing) + linear interpolation.
    Good enough for speech; used offline (benchmark assets), not on the hot path."""
    if src_rate == dst_rate or len(x) == 0:
        return x.astype(np.float32)
    if dst_rate < src_rate:
        cutoff = 0.5 * dst_rate / src_rate  # normalised to src Nyquist=0.5
        taps = 63
        n = np.arange(taps) - (taps - 1) / 2
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
        h /= h.sum()
        x = np.convolve(x, h, mode="same")
    duration = len(x) / src_rate
    n_out = int(round(duration * dst_rate))
    t_out = np.arange(n_out) / dst_rate
    t_in = np.arange(len(x)) / src_rate
    return np.interp(t_out, t_in, x).astype(np.float32)


def encode_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def read_wav_mono16(path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file -> (float32 mono samples, sample_rate)."""
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        width = w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
    x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


class WavHeaderStripper:
    """Streaming: passes raw PCM through, removing a RIFF/WAV header if one appears
    at the start of the stream (some TTS APIs always send one)."""

    def __init__(self) -> None:
        self._buf = b""
        self._done = False

    def feed(self, data: bytes) -> bytes:
        if self._done:
            return data
        self._buf += data
        if len(self._buf) < 12:
            return b""
        if self._buf[:4] != b"RIFF":
            self._done = True
            out, self._buf = self._buf, b""
            return out
        # walk chunks until 'data'
        pos = 12
        while pos + 8 <= len(self._buf):
            cid = self._buf[pos : pos + 4]
            (size,) = struct.unpack("<I", self._buf[pos + 4 : pos + 8])
            if cid == b"data":
                self._done = True
                out = self._buf[pos + 8 :]
                self._buf = b""
                return out
            pos += 8 + size
        return b""  # need more bytes
