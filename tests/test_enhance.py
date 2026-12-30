import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from voice_restore.audio import SR, UserError  # noqa: E402
from voice_restore.enhance import UniPASE  # noqa: E402


def fake(limit_seconds=None):
    """UniPASE with a network that returns its input, and pretends to run out of memory above a length."""
    u = UniPASE.__new__(UniPASE)
    calls = []

    def net(t, sr_in, sr_out, enable_plc):
        calls.append(t.shape[-1] / SR)
        if limit_seconds and calls[-1] > limit_seconds:
            raise torch.cuda.OutOfMemoryError("fake")
        return t

    u.net, u.device = net, "cpu"
    return types.SimpleNamespace(run=u, calls=calls)


@pytest.mark.parametrize("seconds", [0.3, 1, 15, 45.3])
def test_blocks_join_without_seams(voice, seconds):
    x = voice(seconds)
    np.testing.assert_allclose(fake().run(x), x, atol=1e-4)


def test_shorter_blocks_when_memory_is_short(voice):
    x, f = voice(60), fake(limit_seconds=9)
    np.testing.assert_allclose(f.run(x), x, atol=1e-4)
    assert max(f.calls[1:]) <= 16 and f.run.BLOCK <= 9 * SR
    f.calls.clear()
    f.run(x)
    assert max(f.calls) <= 9  # remembered: no more failed attempts


def test_hopeless_memory_is_a_clear_error(voice):
    with pytest.raises(UserError):
        fake(limit_seconds=2).run(voice(20))


def test_silence_stays_silent():
    assert not fake().run(np.zeros(20 * SR, np.float32)).any()
