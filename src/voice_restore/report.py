"""Checks on the finished file, and a list of the places a person should listen to."""
import numpy as np

from .audio import SR, envelope, offset, speech_level
from .i18n import tr
from .text import clock


def _near(e, i):
    return np.percentile(e[max(0, i - 400) : i + 400], 85) + 1e-9


def measure(original, output, tokens=(), clauses=(), lines=()):
    n = min(len(original), len(output))
    eo, ey = envelope(original[:n]), envelope(output[:n])
    r = dict(duration=round(len(original) / SR, 2), duration_diff_ms=round((len(output) - len(original)) / SR * 1000, 1))

    step = max(20, int(n / SR / 40))
    shifts = [offset(original[t * SR : (t + 20) * SR], output[t * SR : (t + 20) * SR]) / 48 for t in range(0, max(1, n // SR - 19), step)]
    r["shift_ms"] = [round(min(shifts), 1), round(float(np.median(shifts)), 1), round(max(shifts), 1)]
    r["clipped_samples"] = int((np.abs(output) > 0.97).sum())
    r["non_finite"] = int((~np.isfinite(output)).sum())

    spoken = [t for t in tokens if t.timed]
    gaps = [(p.end, q.start) for p, q in zip(spoken, spoken[1:]) if q.start - p.end > 0.35]
    if gaps:
        def quiet(e, s, t):
            a = int((s + 0.08) * 100)
            return np.median(e[a : max(a + 3, int((t - 0.05) * 100))]) < 0.3 * _near(e, int(s * 100))

        real = [g for g in gaps if quiet(eo, *g)]
        r["pauses"] = [sum(bool(quiet(ey, *g)) for g in real), len(real)]
    if len(clauses) > 4:
        cut = lambda x, c: x[int(c.speech_start * SR) : int(c.speech_end * SR)]
        d = np.array([20 * np.log10(speech_level(cut(output, c)) / speech_level(cut(original, c))) for c in clauses])
        local = np.array([np.median(d[max(0, i - 8) : i + 9]) for i in range(len(d))])
        r["level_jumps"] = [[c.speech_start, round(float(x), 1)] for c, x in zip(clauses, d - local) if abs(x) > 6]
    if lines:
        shown = np.zeros(len(ey) + 200, bool)
        for s in lines:
            shown[max(0, int(s.start * 100) - 20) : int(s.end * 100) + 20] = True
        voice = (ey > 0.25 * np.percentile(ey, 85)) & ~shown[: len(ey)]
        run = np.convolve(voice, np.ones(100), "same") >= 60
        r["voice_without_subtitle"] = [round(i / 100, 1) for i in np.flatnonzero(run[1:] & ~run[:-1])]
    return r


def suspicious(clauses, before, after, heard, limit=30):
    """Clauses the recogniser understood in the original but not in the result: most likely blurred or altered."""
    out = []
    for c in clauses:
        worse = after[c.index][0] - before[c.index][0]
        if worse >= 3 and worse / after[c.index][1] >= 0.2:
            out.append((worse / after[c.index][1], c.speech_start, c.text, heard[c.index]))
    return sorted(sorted(out, reverse=True)[:limit], key=lambda r: r[1])


def markdown(name, m, base, patches, lost, checks, rates, had_text):
    cell = lambda s: s.replace("|", "\\|").replace("\n", " ")
    o = [f"# {name}", "", tr("## 检查结果", "## Checks"), ""]
    o.append(tr(f"- 时长 {clock(m['duration'])}，与原声相差 {m['duration_diff_ms']} 毫秒", f"- Length {clock(m['duration'])}, {m['duration_diff_ms']} ms different from the original"))
    o.append(tr("- 与原声的时间错位（最小/中间/最大）：", "- Time shift against the original (min/median/max): ") + " / ".join(map(str, m["shift_ms"])) + " ms")
    if "pauses" in m:
        o.append(tr(f"- 停顿保留 {m['pauses'][0]} / {m['pauses'][1]}", f"- Pauses kept: {m['pauses'][0]} of {m['pauses'][1]}"))
    if m["clipped_samples"] or m["non_finite"]:
        o.append(tr(f"- ⚠ 削波 {m['clipped_samples']} 点，异常值 {m['non_finite']} 点", f"- ⚠ {m['clipped_samples']} clipped and {m['non_finite']} invalid samples"))
    if m.get("level_jumps"):
        o.append(tr("- 音量与原声相比突变超过 6 dB：", "- Level jumps of more than 6 dB against the original: ") + ", ".join(clock(t) for t, _ in m["level_jumps"]))
    if m.get("voice_without_subtitle"):
        o.append(tr("- 有人声但没有字幕：", "- Voice without a subtitle: ") + ", ".join(map(clock, m["voice_without_subtitle"])))
    if rates:
        o += ["", tr("## 机器复听的读音差异（越低越清楚，仅供参考）", "## Units misheard by the recogniser (lower is clearer; only a rough guide)"), ""]
        o += [f"- {v}: {100 * x:.1f}%" for v, x in rates.items()]
    if lost:
        o += ["", tr("## 可能漏字，没能自动补上", "## Possibly swallowed words that could not be repaired"), "", ", ".join(f"{clock(a)} ({b - a:.2f}s)" for a, b in lost)]
    if checks:
        o += ["", tr("## 建议用耳朵确认的句子", "## Listen to these first"), ""]
        o += [tr("机器听原声能听对，听修复版却差得较多，最可能是修糊了。机器也会听错，以人耳为准。", "The recogniser understood the original here but not the result, so these are most likely blurred. It also makes mistakes: trust your ears."), ""]
        o += [tr("| 时间 | 文字稿 | 机器从修复版里听到的 |", "| Time | Transcript | Heard in the result |"), "|---|---|---|"]
        o += [f"| {clock(s)} | {cell(t)} | {cell(h)} |" for _, s, t, h in checks]
    if patches:
        why = dict(clearer=tr("更清楚", "clearer"), dropped=tr("补漏字", "swallowed word"), manual=tr("手动指定", "manual"))
        o += ["", tr(f"## 换过的地方（底版：{base}）", f"## Replaced places (base version: {base})"), "", tr("| 开始 | 时长 | 换成 | 原因 |", "| Start | Length | Version | Why |"), "|---|---|---|---|"]
        o += [f"| {clock(p.start)} | {p.end - p.start:.2f}s | {p.source}{'' if p.weight == 1 else f'@{p.weight}'} | {why[p.reason]} |" for p in patches]
    if not had_text:
        o += ["", tr("没有文字稿，所以没有逐句复听和换句。提供 --transcript 效果更可靠。", "No transcript was given, so clauses were not compared by listening back. Results are more reliable with --transcript.")]
    return "\n".join(o) + "\n"
