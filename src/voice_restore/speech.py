"""Speech recognition and per-character timing with Qwen3-ASR (optional extra: pip install .[asr])."""
import sys
import types

import numpy as np
from scipy.signal import resample_poly

from .audio import SR, UserError, quiet_cuts
from .fetch import ALIGNER, ASR
from .i18n import tr
from .text import Segment, attach_times


def _qwen(language=""):
    if language.lower() != "japanese":
        # nagisa is only needed for Japanese and fails to install or load on some systems.
        sys.modules.setdefault("nagisa", types.ModuleType("nagisa"))
    try:
        import qwen_asr
    except ImportError as err:
        raise UserError(tr("需要语音识别组件：pip install -e .[asr]", "speech recognition is not installed: pip install -e .[asr]")) from err
    from transformers.utils import logging

    logging.set_verbosity_error()  # otherwise every batch prints the same harmless notes
    logging.disable_progress_bar()
    return qwen_asr


def _options(device):
    import torch

    return dict(dtype=torch.bfloat16 if device == "cuda" else torch.float32, device_map="cuda:0" if device == "cuda" else "cpu")


def to16k(x):
    return resample_poly(x, 1, SR // 16000).astype(np.float32)


class Recognizer:
    def __init__(self, device="cuda", language="Chinese", words=(), batch=8):
        repo, rev = ASR
        self.model = _qwen(language).Qwen3ASRModel.from_pretrained(repo, revision=rev, max_new_tokens=256, max_inference_batch_size=batch, **_options(device))
        self.language, self.batch = language, batch
        self.context = "、".join(words)
        self.words = set(words)

    def _run(self, clips, context):
        out = self.model.transcribe(audio=[(c, 16000) for c in clips], language=[self.language] * len(clips), context=[context] * len(clips))
        return [r.text.strip() for r in out]

    def listen(self, clips, expected=None):
        """Transcribe 16 kHz clips. `expected` lengths catch the model reciting the word list instead of listening."""
        order = sorted(range(len(clips)), key=lambda i: len(clips[i]))
        texts = [""] * len(clips)
        for k in range(0, len(order), self.batch):
            ids = order[k : k + self.batch]
            for i, t in zip(ids, self._run([clips[i] for i in ids], self.context)):
                limit = 2 * expected[i] + 8 if expected else len(clips[i]) / 16000 * 12 + 8
                texts[i] = self._run([clips[i]], "")[0] if self.context and len(t) > limit else t
        return texts

    def transcribe(self, x, progress=lambda done, total: None):
        """Draft transcript of a whole recording, cut at quiet moments."""
        cuts, y, k, out = quiet_cuts(x), to16k(x), SR // 16000, []
        for i in range(0, len(cuts), self.batch):
            part = cuts[i : i + self.batch]
            for (a, b), t in zip(part, self.listen([y[a // k : b // k] for a, b in part])):
                if t:
                    out.append(Segment(a / SR, b / SR, t))
            progress(min(i + self.batch, len(cuts)), len(cuts))
        return out


class Aligner:
    def __init__(self, device="cuda", language="Chinese", batch=8):
        repo, rev = ALIGNER
        self.model = _qwen(language).Qwen3ForcedAligner.from_pretrained(repo, revision=rev, **_options(device))
        self.language, self.batch = language, batch

    def align(self, x, segments):
        """-> (tokens in order, segments that could not be aligned)"""
        y, tokens, failed = to16k(x), [], []
        plain = lambda t: t.replace("【", "").replace("】", "")
        segments = [s for s in segments if any(c.isalnum() for c in s.text)]
        for i in range(0, len(segments), self.batch):
            part = segments[i : i + self.batch]
            res = self.model.align(audio=[(y[int(s.start * 16000) : int(s.end * 16000)], 16000) for s in part], text=[plain(s.text) for s in part], language=[self.language] * len(part))
            for s, r in zip(part, res):
                try:
                    tokens += attach_times(s.text, [(w.text, round(s.start + w.start_time, 3), round(s.start + w.end_time, 3)) for w in r])
                except ValueError:
                    failed.append(s)
        return tokens, failed
