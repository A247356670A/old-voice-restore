"""Find words the restoration swallowed and put them back from a version that kept them."""
import numpy as np

from .audio import envelope
from .select import Patch


def _relative(e):
    """Loudness relative to the speech within +-4 s."""
    ref = np.empty(len(e))
    for i in range(0, len(e), 50):
        ref[i : i + 50] = np.percentile(e[max(0, i - 400) : i + 450], 85)
    return e / np.maximum(ref, 1e-5)


def _runs(mask):
    d = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return d.reshape(-1, 2)


def find_drops(original, output, guide, shortest=0.12):
    """Places where both the original and an independent restoration hear a voice but the output is silent.

    Requiring the second opinion matters: at sentence ends the original often still has room noise or echo,
    which is loud enough to look like a swallowed word.
    """
    n = min(len(original), len(output), len(guide)) // 480 * 480
    o, y, g = (_relative(envelope(v[:n])) for v in (original, output, guide))
    found = []
    for a, b in _runs((g > 0.3) & (o > 0.3) & (y < 0.06)):
        if found and a - found[-1][1] <= 5 and (y[found[-1][1] : a] < 0.06).all():
            found[-1][1] = int(b)  # the dip between two syllables
        else:
            found.append([int(a), int(b)])
    return [(a / 100, b / 100) for a, b in found if b - a >= round(shortest * 100)]


def find_dropped_words(original, output, sources, tokens, votes=2, audible=0.15):
    """The same question asked character by character, which also finds short or faint words.

    `sources` are the guide and all restored versions. At least `votes` of them must hear something: with one
    vote, audience laughter and breaths would count as words.
    """
    o, y = _relative(envelope(original)), _relative(envelope(output))
    env = [_relative(envelope(v)) for v in sources]
    out = []
    for t in tokens:
        if not t.timed:
            continue
        a, b = int(t.start * 100), max(int(t.start * 100) + 6, int(t.end * 100))
        peak = lambda e: e[a:b].max(initial=0)
        if peak(o) > 0.5 and peak(y) < 0.06 and sum(peak(e) > audible for e in env) >= votes:
            out.append((a / 100, b / 100))
    return out


def merge(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1] + 0.05:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out


def repair(drops, versions, audible=0.15):
    """-> (patches, places no version could fill). versions: {name: samples}, in order of preference."""
    env = {v: _relative(envelope(x)) for v, x in versions.items()}
    patches, lost = [], []
    for s, e in drops:
        a, b = int(s * 100), max(int(s * 100) + 1, int(e * 100))
        level = {v: float(x[a:b].max(initial=0)) for v, x in env.items()}
        good = [v for v in versions if level.get(v, 0) > audible]
        if not good:
            lost.append((s, e))
            continue
        v = max(good, key=lambda v: min(level[v], 0.5))
        # Widen to where the replacement itself goes quiet, so a word is not cut in half.
        x, lo, hi = env[v], a, b
        while lo > max(0, a - 15) and x[lo - 1] > audible:
            lo -= 1
        while hi < min(len(x), b + 15) and x[hi] > audible:
            hi += 1
        patches.append(Patch(lo / 100, hi / 100, v, "dropped"))
    return patches, lost
