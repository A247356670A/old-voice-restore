"""The two neural restorers. UniPASE makes the final sound; Sidon is only used as a guide to where speech is."""
import contextlib
import io
import re
import sys
from pathlib import Path

import numpy as np

from . import fetch
from .audio import SR, UserError, join, offset, overlap_blocks, quiet_cuts, rms, shift, speech_level
from .i18n import tr


def pick_device(name="auto", fraction=None):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda":
        if not torch.cuda.is_available():
            raise UserError(tr("没有可用的 NVIDIA 显卡，可改用 --device cpu --guide none", "no usable NVIDIA GPU; try --device cpu --guide none"))
        if fraction:
            torch.cuda.set_per_process_memory_fraction(fraction)
    return name


def release():
    """Give GPU memory back between stages, so the models never have to fit at the same time."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextlib.contextmanager
def _weights_only():
    """Checkpoints are pickles: load tensors only, so a file can never run code."""
    import torch

    original = torch.load
    torch.load = lambda *a, **k: original(*a, **{**k, "weights_only": True})
    try:
        yield
    finally:
        torch.load = original


class UniPASE:
    """Deterministic: the same input always gives the same output."""

    BLOCK, OVERLAP = 16 * SR, 2 * SR

    def __init__(self, device="cuda"):
        import torch

        w, code = fetch.require("unipase"), fetch.code_dir()
        if not (code / "models" / "unipase.py").is_file():
            raise UserError(tr("还没有下载 UniPASE 代码，请先运行：vrestore setup", "the UniPASE code is missing; run: vrestore setup"))
        added = [str(Path(__file__).parent / "_shim"), str(code)]
        sys.path[:0] = added
        try:
            with _weights_only(), contextlib.redirect_stdout(io.StringIO()):
                # The official code passes this string to eval(): only accept plain numbers.
                layers = torch.load(w / "DeWavLM-Omni.pt", map_location="cpu", mmap=True)["cfg"]["conv_feature_layers"]
                if not re.fullmatch(r"[\d\s,()\[\]+*]+", layers):
                    raise UserError(f"unexpected conv_feature_layers in DeWavLM-Omni.pt: {layers!r}")
                from models.unipase import UniPASE as Net

                net = Net(*(str(w / f) for f in ("DeWavLM-Omni.pt", "Adapter.pt", "Vocoder_DWO-L1.pt", "PostNet.pt")))
        finally:
            for p in added:
                sys.path.remove(p)
        self.net, self.device = net.to(device).eval(), device

    def _block(self, x):
        import torch

        peak = float(np.abs(x).max(initial=0))
        if peak < 1e-4:
            return np.zeros_like(x)
        try:
            with torch.inference_mode():
                t = torch.from_numpy(x * (0.9 / peak)).float()[None].to(self.device)
                y = self.net(t, sr_in=SR, sr_out=SR, enable_plc=False)[0].float().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            y = None  # handled below, once the failed attempt's tensors are gone
        if y is None:
            return self._halves(x)
        y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]
        return y * (rms(x) / (rms(y) + 1e-6))

    def _halves(self, x):
        """Small GPU: do the block in two overlapping parts, each of which may be divided again."""
        release()
        n, over = len(x), SR
        if n < 6 * SR:
            raise UserError(tr("显存不够，请关掉其他占用显卡的程序，或用 --device cpu", "not enough GPU memory: close other programs that use the GPU, or try --device cpu"))
        self.BLOCK = min(self.BLOCK, max(5 * SR, (n + over) // 2))  # use the shorter length from now on
        mid = n // 2
        parts = [(0, self._block(x[: mid + over // 2]), 0, over), (mid - over // 2, self._block(x[mid - over // 2 :]), over, 0)]
        return join(parts, n)

    def __call__(self, x, progress=lambda done, total: None):
        n = len(x)
        if n < SR:  # the network needs some context
            return self._block(np.pad(x, (0, SR - n)))[:n]
        blocks, out = overlap_blocks(n, self.BLOCK, self.BLOCK - self.OVERLAP), []
        for i, (a, b) in enumerate(blocks):
            out.append((a, self._block(x[a:b]), self.OVERLAP if a else 0, self.OVERLAP if b < n else 0))
            progress(i + 1, len(blocks))
        return join(out, n)


class Sidon:
    CONTEXT = SR

    def __init__(self, device="cuda"):
        from transformers import SeamlessM4TFeatureExtractor

        d = fetch.require(f"sidon-{device}")
        self.device = device
        self.features = SeamlessM4TFeatureExtractor(feature_size=80, num_mel_bins=80, sampling_rate=16000, stride=2, padding_side="right", padding_value=1)
        self.encoder, self.decoder = (self._load(d / f"{part}_{device}.pt") for part in ("feature_extractor", "decoder"))

    def _load(self, path):
        import torch

        with open(path, "rb") as f:  # given a path, torch.jit.load fails on Windows if it contains non-English letters
            return torch.jit.load(f, map_location=self.device)

    def _block(self, x):
        import torch
        import torchaudio

        # TorchScript's optimiser recompiles for every new length: minutes of waiting, for the same result.
        with torch.inference_mode(), torch.jit.optimized_execution(False):
            w = torch.from_numpy(0.9 * x / np.abs(x).max()).float()[None]
            w = torchaudio.functional.highpass_biquad(w, SR, 50)
            w = torchaudio.functional.resample(w, SR, 16000)[0]
            w = torch.nn.functional.pad(w, (160, 24160)).numpy()
            f = self.features(w, sampling_rate=16000, return_tensors="pt")["input_features"].to(self.device)
            return self.decoder(self.encoder(f)["last_hidden_state"].transpose(1, 2)).view(-1).float().cpu().numpy()

    def __call__(self, x, progress=lambda done, total: None):
        n, fade, cuts, out = len(x), SR // 100, quiet_cuts(x), []
        for i, (a, b) in enumerate(cuts):
            s, t = max(0, a - self.CONTEXT), min(n, b + self.CONTEXT)
            part = x[s:t]
            if np.abs(part).max(initial=0) < 1e-4:
                y = np.zeros_like(part)
            else:
                y = self._block(part)
                y = np.pad(y, (0, max(0, len(part) - len(y))))[: len(part)]
                y = shift(y, offset(part, y)) * (speech_level(part) / speech_level(y))
            lo, hi = max(0, a - fade), min(n, b + fade)
            out.append((lo, y[lo - s : hi - s].astype(np.float32), 2 * fade if a else 0, 2 * fade if b < n else 0))
            progress(i + 1, len(cuts))
        return join(out, n)
