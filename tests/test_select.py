import numpy as np
import pytest

from voice_restore import clauses, rescue, select
from voice_restore.audio import SR, UserError
from voice_restore.clauses import Clause
from voice_restore.select import Patch
from voice_restore.text import Token


def _clauses(*texts):
    return [Clause(i, i * 3.0, i * 3 + 3.0, i * 3 + 0.1, i * 3 + 2.9, t, "?" in t) for i, t in enumerate(texts)]


def test_only_clear_improvements_are_swapped():
    cs = _clauses("英雄走南闯北", "老汉低头不语", "一二三四五六?", "天高云淡风清")
    base = ["英雄走南闯北", "老汉低头喝酒", "七八九", "哪里哪里哪里"]
    other = ["完全不对的话", "老汉低头不酒", "一二三四五六", "天高云淡风清"]
    s = select.score(cs, {"light": base, "half": other})
    out = select.clearer(cs, s, "light", ["light", "half"])
    # 0: worse, 1: only one unit better, 2: transcript uncertain, 3: clearly better
    assert [(p.start, p.source) for p in out] == [(9.0, "half")]


def test_splice_replaces_only_the_requested_part(voice):
    a, b = voice(6, seed=0), voice(6, seed=0) * 0.5
    marked = b.copy()
    y, done = select.splice(a, [Patch(2, 4, "b", "clearer")], {"b": lambda lo, hi: marked[lo:hi]})
    assert len(done) == 1 and len(y) == len(a)
    np.testing.assert_array_equal(y[: int(1.9 * SR)], a[: int(1.9 * SR)])
    np.testing.assert_array_equal(y[int(4.1 * SR) :], a[int(4.1 * SR) :])
    mid = slice(int(2.5 * SR), int(3.5 * SR))
    np.testing.assert_allclose(y[mid], a[mid], atol=2e-3)  # same content at half level: brought back to level


@pytest.mark.parametrize("span", [(0, 1), (5, 6), (0, 6), (2, 2.02)])
def test_splice_at_the_edges(voice, span):
    a = voice(6)
    y, _ = select.splice(a, [Patch(*span, "b", "manual", 0.5)], {"b": lambda lo, hi: a[lo:hi]})
    np.testing.assert_allclose(y, a, atol=1e-4)


def test_fixes_file(tmp_path):
    p = tmp_path / "fixes.txt"
    p.write_text("# by ear\n0:12.5 0:14 half\n1:00:02-1:00:03 recording@0.3  # blend\n", "utf-8")
    a, b = select.load_fixes(p, ["half", "recording"])
    assert (a.start, a.end, a.source, a.weight) == (12.5, 14, "half", 1)
    assert (b.start, b.source, b.weight) == (3602, "recording", 0.3)
    for bad in ("0:14 0:12 half", "0:12 0:14 nope", "hello", "0:1 0:2 half@7"):
        p.write_text(bad, "utf-8")
        with pytest.raises(UserError):
            select.load_fixes(p, ["half", "recording"])


def test_swallowed_word_is_found_and_restored(voice, noise):
    clean = voice(12, gaps=[(8, 9)])
    recording = clean + noise(12, 0.003)
    out = clean.copy()
    out[int(5 * SR) : int(5.4 * SR)] = 0  # swallowed
    drops = rescue.find_drops(recording, out, clean)
    assert len(drops) == 1 and abs(drops[0][0] - 5) < 0.1 and abs(drops[0][1] - 5.4) < 0.1
    patches, lost = rescue.repair(drops, {"light": out, "half": clean})
    assert not lost and patches[0].source == "half"
    y, _ = select.splice(out, patches, {"half": lambda a, b: clean[a:b]})
    assert not rescue.find_drops(recording, y, clean)
    assert rescue.repair(drops, {"light": out}) == ([], drops)


def test_room_noise_in_a_pause_is_not_a_swallowed_word(voice, noise):
    clean = voice(12, gaps=[(5, 5.6)])
    recording = clean.copy()
    recording[int(5 * SR) : int(5.6 * SR)] += noise(0.6, 0.08)
    assert rescue.find_drops(recording, clean, clean) == []


def test_clauses_cover_the_recording_and_cut_in_pauses(voice, noise):
    pauses = [(3.8, 4.4), (7.9, 8.5), (12.0, 12.6)]
    x = voice(16, gaps=pauses) + noise(16, 1e-4)
    tokens, t, words = [], 0.0, iter("天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏闰余成岁律吕调阳云腾致雨露结为霜金生丽水玉出昆冈剑号巨阙珠称夜光果珍李柰菜重芥姜")
    while t < 15.7:
        hit = next((p for p in pauses if t < p[1] and t + 0.3 > p[0]), None)
        if hit:
            tokens.append(Token("。"))
            t = hit[1]
            continue
        tokens.append(Token(next(words), round(t, 2), round(t + 0.3, 2)))
        t += 0.3
    cs = clauses.build(x, tokens, x)
    assert cs[0].start == 0 and cs[-1].end == 16
    assert all(a.end == b.start for a, b in zip(cs, cs[1:]))
    assert [any(p[0] - 0.1 <= c.end <= p[1] + 0.1 for p in pauses) for c in cs[:-1]] == [True] * (len(cs) - 1)
    assert "".join(c.text for c in cs).count("天") == 1


def test_faint_swallowed_word_needs_two_witnesses(voice, noise):
    clean = voice(12)
    out = clean.copy()
    out[int(5 * SR) : int(5.1 * SR)] = 0  # too short for the text-free check
    recording = clean + noise(12, 0.003)
    words = [Token("字", 4.6, 4.8), Token("，"), Token("漏", 5.01, 5.09), Token("字", 5.3, 5.5)]
    assert rescue.find_dropped_words(recording, out, [clean, clean], words) == [(5.01, 5.09)]
    assert rescue.find_dropped_words(recording, out, [clean, out], words) == []


def test_merge_overlapping_places():
    assert rescue.merge([(5, 6), (1, 2), (5.5, 7), (2.04, 3)]) == [(1, 3), (5, 7)]
