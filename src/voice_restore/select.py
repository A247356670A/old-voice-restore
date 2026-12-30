"""Decide which restored version to use where, and splice the chosen pieces into the base version."""
import re
from dataclasses import asdict, dataclass

import numpy as np

from .audio import SR, UserError, offset, shift, speech_level
from .i18n import tr
from .text import _seconds, difference, read_text, sound_key

FADE = int(0.03 * SR)


@dataclass
class Patch:
    start: float
    end: float
    source: str
    reason: str  # "clearer" | "dropped" | "manual"
    weight: float = 1.0
    before: int = 0  # units heard wrong in the base / in the source (only for "clearer")
    after: int = 0
    text: str = ""

    asdict = asdict


def score(clauses, heard):
    """heard: {version: [text per clause]} -> {version: [(units wrong, units in total)]}"""
    want = [sound_key(c.text) for c in clauses]
    return {v: [(difference(w, sound_key(t)), max(1, len(w))) for w, t in zip(want, texts)] for v, texts in heard.items()}


def error_rate(rows):
    return sum(r[0] for r in rows) / max(1, sum(r[1] for r in rows))


def clearer(clauses, scores, base, versions, min_gain=2, min_share=0.12):
    """Swap a clause only if another version is clearly better: recognisers also mishear, so small gains mean nothing."""
    out = []
    for c in clauses:
        wrong, total = scores[base][c.index]
        v = min(versions, key=lambda v: (scores[v][c.index][0], v != base))
        gain = wrong - scores[v][c.index][0]
        if v != base and not c.unsure and gain >= min_gain and gain / total >= min_share:
            out.append(Patch(c.start, c.end, v, "clearer", before=wrong, after=scores[v][c.index][0], text=c.text))
    return out


def load_fixes(path, known):
    """Corrections made by ear. One per line: START END VERSION[@WEIGHT], times as M:SS.s; # starts a comment."""
    out = []
    for no, line in enumerate(read_text(path).splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([\d:.]+)[\s\-~]+([\d:.]+)\s+(\w+)(?:@([\d.]+))?", line)
        try:
            p = Patch(_seconds(m[1]), _seconds(m[2]), m[3], "manual", float(m[4] or 1))
        except (TypeError, ValueError):
            p = None
        if not p or p.end <= p.start or not 0 < p.weight <= 1:
            raise UserError(tr(f"{path} 第 {no} 行看不懂：{line}（写法：0:12.5 0:14 original）", f"{path} line {no} not understood: {line} (example: 0:12.5 0:14 original)"))
        if p.source not in known:
            raise UserError(tr(f"{path} 第 {no} 行：没有“{p.source}”这个版本，可用的有 ", f"{path} line {no}: no version {p.source!r}; available: ") + ", ".join(known))
        out.append(p)
    return out


def splice(y, patches, readers):
    """Apply patches in order. Each piece is lined up in time and level with what it replaces, then crossfaded."""
    n, y = len(y), y.copy()
    done = []
    for p in patches:
        a, b = max(0, int(p.start * SR)), min(n, int(p.end * SR))
        lo, hi = max(0, a - 2 * FADE), min(n, b + 2 * FADE)
        if b <= a:
            continue
        old = y[lo:hi].copy()
        new = readers[p.source](lo, hi)
        new = np.pad(new, (0, max(0, len(old) - len(new))))[: len(old)]
        if p.reason != "dropped":  # there is nothing to line up with where the base is silent
            new = shift(new, offset(old, new, 1440))
            new = new * np.clip(speech_level(old) / speech_level(new), 0.5, 2)
        g = np.ones(len(old), np.float32)
        ramp = np.linspace(0, 1, 2 * FADE, dtype=np.float32)
        if lo > 0:  # the fade is centred on the border
            k = min(len(g), 3 * FADE)
            g[:FADE] = 0
            g[FADE:k] = ramp[: k - FADE]
        if hi < n:
            k = min(len(g), 3 * FADE)
            tail = np.r_[ramp[::-1], np.zeros(FADE, np.float32)]
            g[-k:] = np.minimum(g[-k:], tail[-k:])
        g *= p.weight
        y[lo:hi] = old * (1 - g) + new * g
        done.append(p)
    return y, done
