"""Divide the recording into clauses of about 2.5-11 s whose borders all fall on quiet moments."""
from dataclasses import dataclass

import numpy as np

from .audio import SR, envelope
from .text import PUNCT


@dataclass
class Clause:
    index: int
    start: float  # borders: clauses touch each other, so the whole recording is covered
    end: float
    speech_start: float  # where the voice really begins and ends
    speech_end: float
    text: str
    unsure: bool


def _db(x):
    return 10 * np.log10(envelope(x) ** 2 + 1e-9)


def _borders(x, tokens):
    """Possible borders between two spoken tokens: (time, index of the next token, loudness there minus bonuses)."""
    e = np.convolve(_db(x), np.ones(5) / 5, "same")
    timed = [k for k, t in enumerate(tokens) if t.timed]
    out = [(0.0, 0, -20.0)]
    for a, b in zip(timed, timed[1:]):
        lo = tokens[a].end - 0.06
        hi = max(tokens[b].start, tokens[a].end) + 0.08
        p, q = max(0, int(lo * 100)), min(len(e), int(hi * 100) + 1)
        if q - p < 3 or p / 100 <= out[-1][0]:
            continue
        k = p + int(e[p:q].argmin())
        near = np.percentile(e[max(0, k - 150) : k + 150], 80)
        punct = any(t.text in PUNCT for t in tokens[a + 1 : b])
        gap = tokens[b].start - tokens[a].end
        out.append((k / 100, b, max(-30.0, e[k] - near) + (0 if punct else 22) - min(8, gap * 20)))
    return out + [(len(x) / SR, len(tokens), -20.0)]


def build(x, tokens, speech, ideal=(2.4, 5.5), longest=11.0):
    """Choose the set of borders with the lowest total cost. `speech` is a cleaned version, used to find voice onsets."""
    c = _borders(x, tokens)
    best, prev = [0.0] + [np.inf] * (len(c) - 1), [0] * len(c)
    for j in range(1, len(c)):
        for i in range(j - 1, -1, -1):
            length = c[j][0] - c[i][0]
            if length > longest and i < j - 1:
                break
            cost = best[i] + c[j][2] + 38 + 20 * max(0, ideal[0] - length) + 5 * max(0, length - ideal[1])
            if cost < best[j]:
                best[j], prev[j] = cost, i
    path = [len(c) - 1]
    while path[-1]:
        path.append(prev[path[-1]])
    path.reverse()

    e, out = _db(speech), []
    for i, j in zip(path, path[1:]):
        part = tokens[c[i][1] : c[j][1]]
        timed = [t for t in part if t.timed]
        if not timed:
            continue
        s, f = c[i][0], c[j][0]
        w = e[int(s * 100) : max(int(s * 100) + 1, int(f * 100))]
        on = np.flatnonzero(w > np.percentile(w, 92) - 28)
        first, last = (on[0], on[-1]) if len(on) else (0, len(w) - 1)
        a = max(s, min(s + first / 100, timed[0].start) - 0.08)
        b = min(f, max(s + last / 100, timed[-1].end) + 0.12)
        text = "".join(t.text for t in part).lstrip(PUNCT + " ”’》").strip()
        out.append(Clause(len(out), round(s, 3), round(f, 3), round(a, 3), round(max(b, a + 0.1), 3), text, any(t.unsure for t in timed)))
    return out


def clips(x16, clauses, pad=0.1):
    """Cut the 16 kHz audio of each clause."""
    return [x16[max(0, int((c.speech_start - pad) * 16000)) : int((c.speech_end + pad) * 16000)] for c in clauses]
