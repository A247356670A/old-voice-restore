"""Transcripts: reading SRT/VTT/JSON/TXT, comparing by sound rather than spelling, and laying out subtitle lines."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .audio import UserError
from .i18n import tr

STOP = "。！？!?…."
PUNCT = STOP + "，；：、,;:"
CLOSERS = "”’」』》）)]\"'"
HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
FILLERS = re.compile(r"[啊呃嗯哎哦呀呐呢吧嘛]")


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Token:
    """One character or word with its time, or a piece of punctuation/space without one."""

    text: str
    start: float | None = None
    end: float | None = None
    unsure: bool = False

    @property
    def timed(self):
        return self.start is not None


def _seconds(stamp):
    total = 0.0
    for part in stamp.strip().replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def stamp(t, comma=","):
    ms = max(0, round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{comma}{ms % 1000:03d}"


def clock(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def read_text(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    raise UserError(tr(f"{path} 的文字编码认不出来，请另存为 UTF-8", f"cannot decode {path}: please save it as UTF-8"))


def parse_subtitles(text):
    arrow = re.compile(r"^\s*((?:\d+:)?\d+:\d+(?:[.,]\d+)?)\s*-->\s*((?:\d+:)?\d+:\d+(?:[.,]\d+)?)")
    lines, out, i = text.replace("\r\n", "\n").replace("\r", "\n").split("\n"), [], 0
    while i < len(lines):
        m = arrow.match(lines[i])
        i += 1
        if not m:
            continue
        body = []
        while i < len(lines) and lines[i].strip() and not arrow.match(lines[i]):
            body.append(re.sub(r"<[^>]*>|\{[^}]*\}", "", lines[i]).strip())
            i += 1
        s, e, joined = _seconds(m[1]), _seconds(m[2]), " ".join(b for b in body if b)
        if joined and e > s:
            out.append(Segment(s, e, joined))
    return sorted(out, key=lambda x: x.start)


def load_transcript(path):
    raw = read_text(path)
    if Path(path).suffix.lower() == ".json":
        try:
            segs = [Segment(float(s["start"]), float(s["end"]), str(s["text"]).strip()) for s in json.loads(raw)]
        except (ValueError, KeyError, TypeError) as err:
            raise UserError(tr(f"{path} 应为 [{{start, end, text}}] 列表", f"{path} must be a list of {{start, end, text}}")) from err
    else:
        segs = parse_subtitles(raw)
    segs = [s for s in segs if s.text and s.end > s.start]
    if not segs:
        raise UserError(tr(f"{path} 里没有读到带时间的文字（支持 srt、vtt、json）", f"no timed text found in {path} (srt, vtt or json)"))
    return segs


def _glue(a, b):
    if not a or not b:
        return a + b
    han_edge = HAN.match(a[-1]) or HAN.match(b[0]) or a[-1] in "，。！？；：、" or b[0] in "，。！？；：、"
    return a + b if han_edge else a + " " + b


def group(segments, shortest=8.0, longest=20.0):
    """Join short subtitle lines into 8-20 s pieces, preferring to break at a real gap: better for alignment."""
    out = []
    for s in segments:
        p = out[-1] if out else None
        if p and s.end - p.start <= longest and s.start - p.end < 1.0 and p.end - p.start < shortest:
            p.text, p.end = _glue(p.text, s.text), max(p.end, s.end)
        else:
            out.append(Segment(s.start, s.end, s.text))
    return out


def split_unsure(text):
    """Text inside 【】 is marked uncertain: kept in subtitles, never used to judge the sound. -> (text, flags)"""
    chars, flags, on = [], [], False
    for c in text:
        if c in "【】":
            on = c == "【"
        else:
            chars.append(c)
            flags.append(on)
    return "".join(chars), flags


def attach_times(text, items):
    """Put aligner output [(word, start, end)] back onto the full text, keeping punctuation and spaces."""
    text, flags = split_unsure(text)
    out, pos = [], 0
    for word, s, e in items:
        # The aligner drops punctuation inside words (e.g. "U.S." -> "US"): match letter by letter.
        i = pos
        while i < len(text) and not text[i].isalnum():
            i += 1
        j = i
        for c in word:
            while j < len(text) and text[j] != c:
                j += 1
            j += 1
        if not word or j > len(text):
            raise ValueError(f"aligned word {word!r} not found in text")
        out += [Token(c) for c in text[pos:i]]
        out.append(Token(text[i:j], s, e, any(flags[i:j])))
        pos = j
    return out + [Token(c) for c in text[pos:]]


def sound_key(text):
    """What it sounds like, as a list of units.

    Chinese becomes toneless pinyin with zh/z, ch/c, sh/s and -ng/-n merged, so an accent is not counted as an
    error; filler words are dropped. Other scripts become lower-case words.
    """
    from pypinyin import lazy_pinyin

    out = []
    for run in re.findall(r"[\u3400-\u9fff\uf900-\ufaff]+|[^\W_]+(?:'[^\W_]+)*", text):
        if HAN.match(run):
            for p in lazy_pinyin(FILLERS.sub("", run)):
                p = p[:-1] if p.endswith("g") and len(p) > 1 else p
                out.append(re.sub(r"^([zcs])h", r"\1", p))
        else:
            out += re.findall(r"[^\W_\u3400-\u9fff\uf900-\ufaff]+(?:'[^\W_]+)*", run.lower())
    return out


def difference(a, b):
    """Edit distance between two sound keys."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def _width(tokens):
    return sum(2 if HAN.match(t.text) else len(t.text) + 1 for t in tokens if t.timed)


def subtitle_lines(tokens, duration, widest=36):
    """Lay timed tokens out as subtitle lines of at most `widest` columns (a Chinese character takes two)."""
    parts, cur = [], []
    for i, t in enumerate(tokens):
        cur.append(t)
        following = tokens[i + 1].text if i + 1 < len(tokens) else ""
        if t.text[-1] in PUNCT and not t.timed and following not in PUNCT + CLOSERS or t.text in CLOSERS and len(cur) > 1 and cur[-2].text in PUNCT:
            parts.append(cur)
            cur = []
    if cur:
        parts.append(cur)
    merged = []
    for p in parts:
        if merged and not any(t.timed for t in p):
            merged[-1] += p
        elif any(t.timed for t in p):
            merged.append(p)
    timed = lambda p: [t for t in p if t.timed]
    split = []
    for p in merged:
        while _width(p) > widest:
            at = [k for k, t in enumerate(p) if t.timed]
            if len(at) < 4:
                break
            edge = min(5, len(at) // 3)
            z = max(range(edge, len(at) - edge), key=lambda z: p[at[z]].start - p[at[z - 1]].end - abs(z - len(at) / 2) * 0.015)
            split.append(p[: at[z]])
            p = p[at[z] :]
        split.append(p)
    rows = []
    for p in split:
        q = rows[-1] if rows else None
        if q and _width(q) + _width(p) <= widest and timed(p)[0].start - timed(q)[-1].end < 0.7 and not re.search(r"[。！？!?….][”’」』》）)\]\"']*\s*$", "".join(t.text for t in q)):
            rows[-1] = q + p
        else:
            rows.append(p)
    out = [Segment(timed(p)[0].start, timed(p)[-1].end, "".join(t.text for t in p).strip()) for p in rows]
    for a, b in zip(out, out[1:] + [Segment(duration + 0.02, 0, "")]):
        a.end = round(max(a.start + 0.05, min(max(a.end + 0.3, a.start + 1.0), b.start - 0.02)), 3)
    return out


def write_srt(path, lines):
    body = "".join(f"{i}\n{stamp(s.start)} --> {stamp(s.end)}\n{s.text.rstrip('，、；：。')}\n\n" for i, s in enumerate(lines, 1))
    Path(path).write_text(body, encoding="utf-8-sig")
