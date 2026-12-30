import pytest

from voice_restore import text
from voice_restore.audio import UserError
from voice_restore.text import Segment, Token


def test_reads_srt_with_missing_blank_lines_and_tags():
    raw = "1\r\n00:00:01,000 --> 00:00:02,500\r\n<i>你好</i>\r\n\r\n2\r\n00:01.0 --> 00:03.0\r\nHello\r\nthere\r\n"
    segs = text.parse_subtitles(raw)
    assert [(s.start, s.end, s.text) for s in segs] == [(1.0, 2.5, "你好"), (1.0, 3.0, "Hello there")]


@pytest.mark.parametrize("enc", ["utf-8", "utf-8-sig", "utf-16", "gb18030"])
def test_common_encodings(tmp_path, enc):
    p = tmp_path / "a.srt"
    p.write_bytes("1\n00:00:01,000 --> 00:00:02,000\n话说天下大势\n".encode(enc))
    assert text.load_transcript(p)[0].text == "话说天下大势"


def test_empty_transcript_is_a_clear_error(tmp_path):
    p = tmp_path / "a.srt"
    p.write_text("nothing here")
    with pytest.raises(UserError):
        text.load_transcript(p)


def test_accent_is_not_an_error_but_a_wrong_word_is():
    key = text.sound_key
    assert key("师傅") == key("四副")  # sh/s
    assert key("英雄") != key("狗熊")
    assert key("金城啊") == key("京城")  # -n/-ng, filler dropped
    assert text.difference(key("Hello, World"), key("hello word")) == 1


def test_attach_times_keeps_punctuation_and_unsure_marks():
    raw = "《三国》，“好”【听】 U.S. ok。"
    items = [(w, i * 0.2, i * 0.2 + 0.2) for i, w in enumerate(["三", "国", "好", "听", "US", "ok"])]
    tokens = text.attach_times(raw, items)
    assert "".join(t.text for t in tokens) == "《三国》，“好”听 U.S. ok。"
    assert [t.text for t in tokens if t.unsure] == ["听"]
    assert [t.text for t in tokens if t.timed] == ["三", "国", "好", "听", "U.S", "ok"]


def test_attach_times_rejects_foreign_words():
    with pytest.raises(ValueError):
        text.attach_times("你好", [("你", 0, 1), ("坏", 1, 2)])


def _timed(s, step=0.2, start=0.0):
    out, t = [], start
    for c in s:
        if text.HAN.match(c):
            out.append(Token(c, round(t, 3), round(t + step, 3)))
            t += step
        else:
            out.append(Token(c))
            t += 0.5 if c in "。，" else 0
    return out


def test_subtitle_lines_are_ordered_short_and_complete():
    raw = "话说天下大势，分久必合，合久必分。“这一回书说的是，一位老英雄带着九个徒弟走南闯北行侠仗义打抱不平的故事。”听众都叫好！"
    lines = text.subtitle_lines(_timed(raw), 60)
    assert "".join(s.text for s in lines) == raw
    assert all(a.end < b.start and a.start < a.end for a, b in zip(lines, lines[1:]))
    assert all(sum(bool(text.HAN.match(c)) for c in s.text) <= 18 for s in lines)
    assert not any(s.text[0] in "，。！”" for s in lines)


def test_srt_round_trip(tmp_path):
    p = tmp_path / "o.srt"
    text.write_srt(p, [Segment(0.5, 3661.25, "第一行。"), Segment(3662, 3663, "二")])
    assert "01:01:01,250" in p.read_text("utf-8-sig")
    assert [s.text for s in text.load_transcript(p)] == ["第一行", "二"]


def test_group_joins_short_lines_but_not_across_gaps():
    segs = [Segment(0, 2, "一"), Segment(2.1, 4, "二"), Segment(9, 10, "三"), Segment(10, 11, "one"), Segment(11, 12, "two")]
    assert [s.text for s in text.group(segs)] == ["一二", "三one two"] or [s.text for s in text.group(segs)] == ["一二", "三onetwo"]
