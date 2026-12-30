"""Mask-based noise reduction. The masks only turn parts of the original down: they can never add a sound."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter
from scipy.signal import istft, stft

from .audio import SR, join, offset, quiet_cuts, shift

LIGHT = dict(fs=SR, nperseg=2048, noverlap=1536)
FUSE = dict(fs=SR, nperseg=1536, noverlap=1152)
CONTEXT = SR


def _fit(y, n):
    return np.pad(y, (0, max(0, n - len(y))))[:n].astype(np.float32)


def light_block(x, guide, depth_db=7.0):
    """Gentle noise reduction: where the guide hears no speech, turn the original down by at most `depth_db`."""
    X, S = stft(x, **LIGHT)[2], stft(guide, **LIGHT)[2]
    P = np.maximum(uniform_filter(np.abs(X) ** 2, 3), 0)
    Q = np.maximum(uniform_filter(np.abs(S) ** 2, 5), 0)
    noise = np.maximum(np.percentile(P, 8, axis=1, keepdims=True) * 1.5, 1e-12)
    gain = np.maximum(np.sqrt(Q / (Q + noise)), 10 ** (-depth_db / 20))
    return _fit(istft(X * gain, **LIGHT)[1], len(x))


def _calibrate(P, clean, active):
    """Match the guide's average spectrum to the original's, so the two can be compared bin by bin."""
    want = gaussian_filter1d(clean[:, active].mean(1), 6)
    have = gaussian_filter1d(P[:, active].mean(1), 6) + 1e-14
    return gaussian_filter(P * (want / have)[:, None], (0.7, 0.7))


def guided_block(x, a, b):
    """Stronger noise reduction: two independent restorations vote on where speech is; the sound stays the original's."""
    a, b = (shift(g, offset(x, g, 2880)) for g in (a, b))
    X, A, B = (stft(v, **FUSE)[2] for v in (x, a, b))
    PX, PA, PB = gaussian_filter(np.abs(X) ** 2, (1, 1)), np.abs(A) ** 2, np.abs(B) ** 2
    e = gaussian_filter1d(PA.sum(0), 2)
    quiet, active = e <= np.quantile(e, 0.15), e >= np.quantile(e, 0.5)
    noise = np.maximum(np.median(PX[:, quiet], 1, keepdims=True) * 1.2, 1e-12)
    clean = np.maximum(PX - noise, 0)
    A, B = _calibrate(PA, clean, active), _calibrate(PB, clean, active)
    target = 0.7 * np.maximum(A, B) + 0.3 * np.sqrt(A * B)
    speech = 0.5 * target + 0.5 * np.minimum(clean, 4 * target)
    mask = np.sqrt(speech / (speech + 0.7 * noise))
    loud = gaussian_filter1d(np.maximum(e, 1e-12), 3)
    gate = np.clip((10 * np.log10(loud / np.quantile(loud, 0.9)) + 45) / 20, 0, 1)
    mask = np.maximum(gaussian_filter(mask, (0.5, 0.6)), 0.16) * (0.2 + 0.8 * gaussian_filter1d(gate, 3))
    return _fit(istft(X * mask, **FUSE)[1], len(x))


def _by_blocks(fn, *tracks):
    x, n, fade = tracks[0], len(tracks[0]), SR // 100

    def run(cut):
        a, b = cut
        s, t = max(0, a - CONTEXT), min(n, b + CONTEXT)
        if np.abs(x[s:t]).max(initial=0) < 1e-4 or t - s < 4096:
            y = x[s:t].copy()
        else:
            y = fn(*(v[s:t] for v in tracks))
        lo, hi = max(0, a - fade), min(n, b + fade)
        return lo, y[lo - s : hi - s], 2 * fade if a else 0, 2 * fade if b < n else 0

    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        return join(pool.map(run, quiet_cuts(x)), n)


def light(x, guide):
    return _by_blocks(light_block, x, guide)


def guided(x, a, b):
    return _by_blocks(guided_block, x, a, b)
