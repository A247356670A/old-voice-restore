"""Audio basics: ffmpeg in/out, level, time offset, quiet cutting points, and joining processed blocks."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .i18n import tr

SR = 48000
HOP = SR // 100  # 10 ms envelope step


class UserError(RuntimeError):
    """A problem the user can fix; shown without a traceback."""


def _tool(name):
    path = shutil.which(name)
    if not path:
        raise UserError(tr(f"找不到 {name}，请先安装 ffmpeg 并加入 PATH", f"{name} not found: install ffmpeg and put it on PATH"))
    return path


def ffmpeg(*args, cwd=None):
    cmd = [_tool("ffmpeg"), "-nostdin", "-hide_banner", "-nostats", "-y", *map(str, args)]
    r = subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    log = r.stderr.decode("utf-8", "replace")
    if r.returncode:
        raise UserError("ffmpeg: " + " | ".join(log.strip().splitlines()[-4:]))
    return log


def probe(path):
    cmd = [_tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        raise UserError(tr(f"打不开 {path}", f"cannot open {path}") + ": " + r.stderr.decode("utf-8", "replace").strip()[-300:])
    info = json.loads(r.stdout)
    audio = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    video = [s for s in info["streams"] if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not audio:
        raise UserError(tr(f"{path} 里没有声音", f"{path} has no audio stream"))
    return dict(
        channels=int(audio[0]["channels"]),
        video_codec=video[0]["codec_name"] if video else None,
        duration=float(info["format"].get("duration") or 0),
    )


def extract(src, dst, channel=None):
    """Decode to 48 kHz mono 16-bit WAV: a mix of all channels, or a single one."""
    pick = ["-af", f"pan=mono|c0=c{channel}"] if channel is not None else ["-ac", "1"]
    ffmpeg("-v", "error", "-i", src, "-map", "0:a:0", "-vn", *pick, "-ar", SR, "-c:a", "pcm_s16le", dst)


def read(path, start=0, stop=None):
    x, sr = sf.read(str(path), dtype="float32", start=start, stop=stop)
    assert sr == SR and x.ndim == 1, f"{path}: expected 48 kHz mono"
    return x


def write(path, x):
    """Write atomically, so an interrupted run never leaves a half-written file that looks finished."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    peak = float(np.abs(x).max(initial=0))
    sf.write(str(tmp), x * min(1.0, 0.95 / peak) if peak else x, SR, format="WAV", subtype="PCM_16")
    os.replace(tmp, path)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def envelope(x, hop=HOP):
    n = len(x) // hop
    return np.sqrt((x[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1))


def speech_level(x):
    """RMS of the louder half of the 20 ms frames, so pauses do not pull the level down."""
    e = envelope(x, SR // 50)
    if not len(e):
        return 1e-9
    top = np.sort(e)[-max(1, len(e) // 2):]
    return float(np.sqrt((top**2).mean())) + 1e-9


def offset(a, b, limit=4800):
    """How many samples b lags behind a (1 ms resolution, compares loudness envelopes)."""
    ea, eb = envelope(a, 48), envelope(b, 48)
    n = min(len(ea), len(eb))
    if n < 3:
        return 0
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    k = min(limit // 48, n - 1)
    size = 2 * n
    c = np.fft.irfft(np.fft.rfft(eb, size) * np.conj(np.fft.rfft(ea, size)), size)
    c = np.r_[c[-k:], c[: k + 1]] if k else c[:1]
    return (int(c.argmax()) - k) * 48


def shift(x, d):
    """Move x earlier by d samples (later if negative), filling with silence."""
    if d == 0:
        return x
    y = np.zeros_like(x)
    if abs(d) < len(x):
        if d > 0:
            y[:-d] = x[d:]
        else:
            y[-d:] = x[:d]
    return y


def quiet_cuts(x, shortest=12, longest=24):
    """Split into blocks of 12-24 s, cutting at the quietest moment in that range."""
    e = envelope(x)
    if not len(e):
        return [(0, len(x))]
    e = np.convolve(e, np.ones(20) / 20, "same")
    out, s = [], 0
    while len(e) - s > longest * 100:
        c = s + shortest * 100 + int(np.argmin(e[s + shortest * 100 : s + longest * 100]))
        out.append((s * HOP, c * HOP))
        s = c
    out.append((s * HOP, len(x)))
    return out


def overlap_blocks(n, size, step):
    """Fixed blocks [a, b) of `size` every `step`; the last one always reaches n."""
    overlap = size - step
    return [(a, min(n, a + size)) for a in range(0, max(1, n - overlap), step)]


def join(blocks, n):
    """Overlap-add of (start, samples, fade_in, fade_out); the weights are normalised."""
    y, w = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for a, x, fade_in, fade_out in blocks:
        x = x[: n - a]
        g = np.ones(len(x), np.float32)
        if fade_in:
            g[:fade_in] = np.linspace(0, 1, fade_in + 2, dtype=np.float32)[1:-1][: len(g)]
        if fade_out:
            g[-fade_out:] *= np.linspace(1, 0, fade_out + 2, dtype=np.float32)[1:-1][-len(g):]
        y[a : a + len(x)] += x * g
        w[a : a + len(x)] += g
    return y / np.maximum(w, 1e-6)


def finish(src, dst, target_lufs=-18.0):
    """Bring the whole file to one loudness with a plain gain plus a limiter (no per-sentence levelling)."""
    log = ffmpeg("-i", src, "-af", "loudnorm=print_format=json", "-f", "null", "-")
    measured = float(json.loads(log[log.rfind("{") : log.rfind("}") + 1])["input_i"])
    gain = target_lufs - measured if np.isfinite(measured) else 0.0
    dst = Path(dst)
    codec = {
        ".wav": ["-c:a", "pcm_s16le"],
        ".flac": ["-c:a", "flac"],
        ".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
        ".m4a": ["-c:a", "aac", "-b:a", "192k"],
        ".ogg": ["-c:a", "libvorbis", "-q:a", "6"],
    }.get(dst.suffix.lower())
    if codec is None:
        raise UserError(tr(f"不支持输出 {dst.suffix} 格式", f"unsupported output format {dst.suffix}"))
    limiter = f"volume={gain:.2f}dB,alimiter=limit=0.9:attack=2:release=60:level=disabled"
    ffmpeg("-v", "error", "-i", src, "-af", limiter, "-ar", SR, *codec, dst)
    return gain
