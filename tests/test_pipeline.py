"""The whole job with stand-ins for the neural models: checks the plumbing, not the sound quality."""
import json
import types

import numpy as np
import pytest

from voice_restore import audio, cli, enhance, i18n, speech, text
from voice_restore.audio import SR

SAID = ["天地玄黄宇宙洪荒", "日月盈昃辰宿列张", "寒来暑往秋收冬藏", "闰余成岁律吕调阳"]
SWALLOWED = (5.2, 5.8)


@pytest.fixture
def fakes(monkeypatch):
    calls = []

    class Net:
        def __init__(self, device):
            calls.append(type(self).__name__)

    class Sidon(Net):
        def __call__(self, x, progress=None):
            return denoised(x)

    class UniPASE(Net):
        """Swallows a word, except when the input still has all its noise."""

        def __call__(self, x, progress=None):
            y = denoised(x)
            noisy = audio.rms(x[int(3.6 * SR) : int(3.9 * SR)])
            if noisy < 0.007:  # only the denoised inputs
                y[int(SWALLOWED[0] * SR) : int(SWALLOWED[1] * SR)] = 0
            return y

    class Recognizer(Net):
        def __init__(self, device, language, words=()):
            super().__init__(device)

        def listen(self, clips, expected=None):
            return ["".join(SAID)[:n] for n in expected] if expected else [""] * len(clips)

        def transcribe(self, x, progress=None):
            return [text.Segment(4 * i, 4 * i + 3.4, t) for i, t in enumerate(SAID)]

    class Aligner(Net):
        def __init__(self, device, language):
            super().__init__(device)

        def align(self, x, segs):
            out = []
            for s in segs:
                words = [c for c in s.text if text.HAN.match(c)]
                # four spoken passages of 3.4 s, one every 4 s
                at = [4 * (i // 8) + 0.42 * (i % 8) for i in range(len(words))]
                out += text.attach_times(s.text, [(w, s.start + t, s.start + t + 0.4) for w, t in zip(words, at)])
            return out, []

    def denoised(x):
        e = np.convolve(audio.envelope(x), np.ones(9) / 9, "same")
        gate = np.repeat(e > 0.15 * np.percentile(e, 85), audio.HOP)
        return (x[: len(gate)] * gate).astype(np.float32)

    monkeypatch.setattr(enhance, "Sidon", Sidon)
    monkeypatch.setattr(enhance, "UniPASE", UniPASE)
    monkeypatch.setattr(enhance, "pick_device", lambda *a: "cpu")
    monkeypatch.setattr(speech, "Recognizer", Recognizer)
    monkeypatch.setattr(speech, "Aligner", Aligner)
    monkeypatch.setattr(speech, "_qwen", lambda *a: types.ModuleType("qwen_asr"))
    monkeypatch.setattr(i18n, "_lang", "zh")
    return calls


@pytest.fixture
def recording(tmp_path, voice, noise):
    x = voice(16, gaps=[(4 * i + 3.4, 4 * i + 4) for i in range(4)]) + noise(16, 0.01)
    folder = tmp_path / "旧录音 1"
    folder.mkdir()
    audio.write(folder / "讲话.wav", x)
    srt = "".join(f"{i + 1}\n{text.stamp(4 * i)} --> {text.stamp(4 * i + 3.4)}\n{t}。\n\n" for i, t in enumerate(SAID))
    (folder / "讲话.srt").write_text(srt, encoding="utf-8")
    return folder / "讲话.wav"


def test_full_run_with_transcript(recording, fakes, capsys):
    before = recording.read_bytes()
    assert cli.main(["restore", str(recording)]) == 0
    folder = recording.parent
    out = audio.read(folder / "讲话_restored.wav")
    assert len(out) == 16 * SR
    assert recording.read_bytes() == before
    data = json.loads((folder / "讲话_restored.work" / "report.json").read_text(encoding="utf-8"))
    assert data["checks"]["pauses"][0] == data["checks"]["pauses"][1] > 0
    assert not np.any(audio.read(folder / "讲话_restored.work" / "out_light.wav")[int(5.3 * SR) : int(5.7 * SR)])  # the fake did swallow it
    dropped = [p for p in data["patches"] if p["reason"] == "dropped"]
    assert dropped and data["not_repaired"] == []
    assert audio.rms(out[int(5.3 * SR) : int(5.7 * SR)]) > 0.01  # the word is back
    subs = text.load_transcript(folder / "讲话_restored.srt")
    assert "".join(s.text for s in subs) == "".join(SAID)
    assert "停顿保留" in (folder / "讲话_restored_report.md").read_text(encoding="utf-8")


def test_second_run_reuses_everything_and_applies_fixes(recording, fakes, tmp_path):
    assert cli.main(["restore", str(recording)]) == 0
    fakes.clear()
    fixes = tmp_path / "fixes.txt"
    fixes.write_text("0:09 0:10 recording\n", encoding="utf-8")
    assert cli.main(["restore", str(recording), "--fixes", str(fixes)]) == 0
    assert set(fakes) <= {"Recognizer"}  # only the new result is listened to
    report = (recording.parent / "讲话_restored_report.md").read_text(encoding="utf-8")
    assert "手动指定" in report


def test_changed_input_is_not_mixed_with_old_results(recording, fakes, voice):
    assert cli.main(["restore", str(recording), "--no-transcript"]) == 0
    audio.write(recording, voice(20, seed=5))
    fakes.clear()
    assert cli.main(["restore", str(recording), "--no-transcript"]) == 0
    assert "UniPASE" in fakes
    assert len(audio.read(recording.parent / "讲话_restored.wav")) == 20 * SR


def test_fast_mode_needs_no_speech_recognition(recording, fakes):
    assert cli.main(["restore", str(recording), "--no-transcript", "--guide", "none", "-o", str(recording.parent / "out" / "a.flac")]) == 0
    assert fakes == ["UniPASE"]
    assert {p.name for p in (recording.parent / "out").iterdir()} == {"a.flac", "a_report.md", "a.work"}


def test_auto_transcript(recording, fakes):
    recording.with_suffix(".srt").unlink()
    assert cli.main(["restore", str(recording), "--auto-transcript"]) == 0
    assert (recording.parent / "讲话_restored.srt").is_file()


def test_video_gets_new_sound_and_subtitles(recording, fakes, tmp_path):
    movie = tmp_path / "v.mp4"
    audio.ffmpeg("-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=160x120:r=5:d=16", "-i", recording, "-c:v", "mpeg4", "-c:a", "aac", movie)
    srt = recording.with_suffix(".srt")
    assert cli.main(["restore", str(movie), "--transcript", str(srt)]) == 0
    info = audio.probe(tmp_path / "v_restored_video.mp4")
    assert info["video_codec"] == "mpeg4" and abs(info["duration"] - 16) < 0.5


def test_folder_keeps_going_after_a_bad_file(recording, fakes, tmp_path):
    (recording.parent / "坏的.mp3").write_bytes(b"not audio")
    assert cli.main(["restore", str(recording.parent), "-o", str(tmp_path / "all")]) == 1
    assert (tmp_path / "all" / "讲话_restored.wav").is_file()


def test_mistakes_are_explained_not_dumped(recording, fakes, capsys):
    assert cli.main(["restore", "没有这个文件.mp3"]) == 2
    assert cli.main(["restore", str(recording), "-o", str(recording)]) == 2
    late = recording.with_name("late.srt")
    late.write_text("1\n01:00:00,000 --> 01:00:02,000\n别的文件\n", encoding="utf-8")
    assert cli.main(["restore", str(recording), "--transcript", str(late)]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and err.count("错误：") == 3
