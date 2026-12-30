import numpy as np
import pytest

from voice_restore import audio, denoise
from voice_restore.audio import SR


def test_offset_finds_delay_and_shift_undoes_it(voice):
    x = voice(4, gaps=[(1.1, 1.5), (2.7, 3.0)])
    late = np.roll(x, 480)
    assert audio.offset(x, late) == 480
    assert audio.offset(x, audio.shift(late, 480)) == 0


def test_quiet_cuts_cover_everything_and_land_in_pauses(voice, noise):
    x = voice(60, gaps=[(15, 16), (33, 34), (50, 51)]) + noise(60, 1e-4)
    cuts = audio.quiet_cuts(x)
    assert cuts[0][0] == 0 and cuts[-1][1] == len(x)
    assert all(a[1] == b[0] for a, b in zip(cuts, cuts[1:]))
    assert 15 <= cuts[0][1] / SR <= 16


@pytest.mark.parametrize("seconds", [0.5, 15.9, 16, 16.1, 29.9, 30, 30.1, 75])
def test_overlapping_blocks_rebuild_the_signal(noise, seconds):
    x = noise(seconds, 0.1)
    size, over = 16 * SR, 2 * SR
    blocks = audio.overlap_blocks(len(x), size, size - over)
    y = audio.join([(a, x[a:b], over if a else 0, over if b < len(x) else 0) for a, b in blocks], len(x))
    assert blocks[-1][1] == len(x)
    np.testing.assert_allclose(y, x, atol=1e-5)


def test_light_denoise_only_attenuates(voice, noise):
    clean = voice(6, gaps=[(2, 3.5)])
    x = clean + noise(6, 0.02)
    y = denoise.light(x, clean)
    gap = slice(int(2.3 * SR), int(3.2 * SR))
    assert audio.rms(y[gap]) < 0.6 * audio.rms(x[gap])
    assert audio.rms(y[gap]) > 0.3 * audio.rms(x[gap])  # never more than about 7 dB: the room stays audible
    assert np.corrcoef(y[: 2 * SR], clean[: 2 * SR])[0, 1] > 0.97


def test_guided_denoise_is_stronger_and_keeps_length(voice, noise):
    clean = voice(8, gaps=[(3, 4.5)])
    x = clean + noise(8, 0.02)
    y = denoise.guided(x, clean, clean)
    gap = slice(int(3.3 * SR), int(4.2 * SR))
    assert len(y) == len(x) and np.isfinite(y).all()
    assert audio.rms(y[gap]) < 0.25 * audio.rms(x[gap])


def test_silence_does_not_crash():
    x = np.zeros(5 * SR, np.float32)
    assert not denoise.light(x, x).any()
    assert not denoise.guided(x, x, x).any()


def test_ffmpeg_round_trip(tmp_path, voice):
    x = voice(3)
    audio.write(tmp_path / "in.wav", x)
    assert audio.probe(tmp_path / "in.wav")["channels"] == 1
    audio.finish(tmp_path / "in.wav", tmp_path / "名字 with space.mp3", -18)
    audio.extract(tmp_path / "名字 with space.mp3", tmp_path / "back.wav")
    y = audio.read(tmp_path / "back.wav")
    assert abs(len(y) - len(x)) < SR // 10


def test_bad_output_format(tmp_path, voice):
    audio.write(tmp_path / "in.wav", voice(3))
    with pytest.raises(audio.UserError):
        audio.finish(tmp_path / "in.wav", tmp_path / "x.xyz")
