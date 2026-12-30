"""How much noise can be undone? Damage a clean recording in known ways, restore it, and compare.

    python tools/noise_bench.py clean.wav --text "what is said" [--noise crowd.wav] [--snr 10 5 0 -5] [-o folder]

Reported for every kind of damage, before -> after restoring:
  misheard  share of sounds the recogniser gets wrong
  pauses    loudness of the pauses relative to speech (lower is quieter background)
  match     how well the loudness curve follows the clean recording (1.0 = identical rhythm and stress)
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from voice_restore import audio, denoise, fetch
from voice_restore.audio import SR
from voice_restore.enhance import Sidon, UniPASE, pick_device, release
from voice_restore.speech import Recognizer, to16k
from voice_restore.text import difference, sound_key


def pink(n, rng):
    spec = np.fft.rfft(rng.normal(size=n))
    spec /= np.sqrt(np.maximum(np.arange(len(spec)), 20))
    return np.fft.irfft(spec, n)


def at_snr(x, noise, snr):
    noise = np.resize(noise, len(x)).astype(np.float32)
    y = x + noise * (audio.speech_level(x) / audio.rms(noise) * 10 ** (-snr / 20))
    return y * (0.9 / np.abs(y).max())


def damages(x, noise, snrs, rng):
    t = np.arange(len(x)) / SR
    phone = sosfiltfilt(butter(4, [300, 3400], "band", fs=SR, output="sos"), x)
    hum = sum(np.sin(2 * np.pi * 50 * k * t) / k for k in (1, 2, 3, 5))
    loud = x / np.abs(x).max()
    out = {"clean": x}
    out |= {f"noise {s:+d} dB": at_snr(x, noise, s) for s in snrs}
    out["telephone band + hiss"] = at_snr(phone, pink(len(x), rng), 15)
    out["overdriven (clipped)"] = np.clip(loud * 8, -1, 1) * 0.8
    out["mains hum 0 dB"] = at_snr(x, hum, 0)
    return {k: v.astype(np.float32) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clean")
    p.add_argument("--text", required=True)
    p.add_argument("--noise", help="recording of real noise (default: pink noise)")
    p.add_argument("--snr", type=int, nargs="+", default=[10, 5, 0, -5])
    p.add_argument("--language", default="Chinese")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--gpu-fraction", type=float)
    p.add_argument("-o", "--output", help="keep the damaged and restored files here")
    a = p.parse_args()
    device, rng = pick_device(a.device, a.gpu_fraction), np.random.default_rng(0)

    with tempfile.TemporaryDirectory() as tmp:
        def load(path):
            audio.extract(path, Path(tmp) / "x.wav")
            return audio.read(Path(tmp) / "x.wav")

        clean = load(a.clean)
        noise = load(a.noise) if a.noise else pink(len(clean), rng)
    bad = damages(clean, noise, a.snr, rng)

    net = Sidon("cuda" if fetch.have("sidon-cuda") and torch.cuda.is_available() else "cpu")
    guide = {k: net(v) for k, v in bad.items()}
    print("guide done", file=sys.stderr, flush=True)
    del net
    release()
    net = UniPASE(device)
    good = {k: net(denoise.light(v, guide[k])) for k, v in bad.items()}
    print("restoring done", file=sys.stderr, flush=True)
    del net
    release()

    want = sound_key(a.text)
    cuts = audio.quiet_cuts(clean)
    rec = Recognizer(device, a.language)

    def misheard(x):
        y = to16k(x)
        heard = " ".join(rec.listen([y[s // 3 : e // 3] for s, e in cuts]))
        return 100 * difference(want, sound_key(heard)) / max(1, len(want))

    e = audio.envelope(clean)
    speech, pause = e > 0.3 * np.percentile(e, 85), e < 0.02 * np.percentile(e, 85)

    def pauses(x):
        v = audio.envelope(x)
        return 20 * np.log10((np.median(v[pause]) + 1e-5) / np.median(v[speech])) if pause.sum() > 20 else float("nan")

    def match(x):
        return np.corrcoef(np.sqrt(audio.envelope(x)), np.sqrt(e))[0, 1]

    print("| Damage | Misheard | Pauses | Match |\n|---|---|---|---|")
    for k in bad:
        b, g = bad[k], good[k]
        print(f"| {k} | {misheard(b):.0f}% → {misheard(g):.0f}% | {pauses(b):.0f} → {pauses(g):.0f} dB | {match(b):.2f} → {match(g):.2f} |", flush=True)
        if a.output:
            out = Path(a.output)
            out.mkdir(parents=True, exist_ok=True)
            name = "".join(c if c.isalnum() or c in "+-" else "_" for c in k)
            audio.write(out / f"{name}_before.wav", b)
            audio.write(out / f"{name}_after.wav", g)


if __name__ == "__main__":
    main()
