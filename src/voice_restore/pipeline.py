"""The whole job for one recording. Every step is stored in a work folder, so an interrupted run continues."""
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio, clauses, denoise, rescue, report, select, text, video
from .audio import SR, UserError
from .i18n import tr

VERSION = "1"  # raise when a step's result changes, so old work folders are not reused

# What each version feeds to UniPASE:
#   light     original after gentle noise reduction (the usual base: best overall impression in listening tests)
#   original  the recording as it is
#   channel   only the cleaner one of the two stereo channels
#   guided    original after stronger noise reduction steered by two restorations
#   half      original and light mixed half and half
VERSIONS = ("light", "original", "channel", "guided", "half")


@dataclass
class Options:
    mode: str = "auto"  # auto | fast | full
    base: str = "light"
    guide: str = "sidon"  # sidon | none
    device: str = "auto"
    gpu_fraction: float | None = None
    language: str = "Chinese"
    words: tuple = ()
    lufs: float = -18.0
    transcript: str | None = None
    auto_transcript: bool = False
    fixes: str | None = None
    burn_subtitles: bool = False
    font: str | None = None
    min_gain: int = 2
    min_share: float = 0.12


class Job:
    def __init__(self, src, out, work, options, say=print):
        self.src, self.out, self.work, self.o, self.say = Path(src), Path(out), Path(work), options, say
        if not self.src.is_file():
            raise UserError(tr(f"找不到文件 {src}", f"no such file: {src}"))
        if self.out.resolve() == self.src.resolve():
            raise UserError(tr("输出不能覆盖原录音", "the output must not overwrite the original recording"))
        self.work.mkdir(parents=True, exist_ok=True)
        st = self.src.stat()
        self.id = f"{VERSION}|{self.src.resolve()}|{st.st_size}|{st.st_mtime_ns}"
        self._unipase = None
        self._keys = {}

    # ---- stored steps -------------------------------------------------------------------------------------------
    def step(self, name, needs, make, label=None):
        """Run make(path) unless the stored result was produced from exactly the same inputs."""
        path = self.work / name
        key = hashlib.sha256("|".join([self.id, name, *(self._keys.get(n, str(n)) for n in needs)]).encode()).hexdigest()
        note = path.with_name(path.name + ".key")
        self._keys[name] = key
        if path.is_file() and note.is_file() and note.read_text() == key:
            return path
        note.unlink(missing_ok=True)
        t = time.time()
        make(path)
        note.write_text(key)
        if label:
            self.say(f"  {label}  {time.time() - t:.0f}s")
        return path

    def wav(self, name, needs, make, label=None):
        return self.step(name + ".wav", needs, lambda p: audio.write(p, make()), label)

    def table(self, name, needs, make, label=None):
        def save(p):
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(make(), ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, p)

        return json.loads(self.step(name + ".json", needs, save, label).read_text(encoding="utf-8"))

    def load(self, name):
        return audio.read(self.work / f"{name}.wav")

    # ---- models, one at a time ----------------------------------------------------------------------------------
    def unipase(self):
        from .enhance import UniPASE

        if self._unipase is None:
            self._unipase = UniPASE(self.device)
        return self._unipase

    def drop_unipase(self):
        from .enhance import release

        self._unipase = None
        release()

    def progress(self, label):
        last = [time.time()]

        def show(done, total):
            if time.time() - last[0] > 20 and done < total:
                last[0] = time.time()
                self.say(f"    {label} {100 * done // total}%")

        return show

    # ---- steps --------------------------------------------------------------------------------------------------
    def prepare(self):
        self.info = audio.probe(self.src)
        self.step("src.wav", [], lambda p: audio.extract(self.src, p), tr("读取声音", "read the sound"))
        self.x = self.load("src")
        if len(self.x) < SR // 2 or np.abs(self.x).max(initial=0) < 1e-4:
            raise UserError(tr("录音太短或完全无声", "the recording is too short or silent"))
        self.stereo = self.info["channels"] == 2 and "channel" in self.versions and self._cleaner_channel()

    def _cleaner_channel(self):
        """Keep the channel with the larger distance between speech and pauses; False if both are the same."""
        info = self.work / "channel.json"

        def make(path):
            both = []
            for c in (0, 1):
                tmp = self.work / f"channel{c}.tmp.wav"
                audio.extract(self.src, tmp, channel=c)
                both.append(audio.read(tmp))
                tmp.unlink()
            n = min(map(len, both))
            a, b = both[0][:n], both[1][:n]
            same = audio.rms(a - b) < 0.02 * max(audio.rms(a), audio.rms(b), 1e-9)

            def span(x):
                e = audio.envelope(x)
                return 20 * np.log10((np.percentile(e, 85) + 1e-9) / (np.percentile(e, 10) + 1e-6))

            best = int(span(b) > span(a))
            info.write_text(json.dumps(dict(same=bool(same), channel=best)))
            audio.write(path, both[best])

        self.step("channel_in.wav", [], make)
        return not json.loads(info.read_text())["same"]

    def restore(self, name, source_file):
        def make():
            y = self.unipase()(self.load(source_file), self.progress(name))
            return y

        self.wav(f"out_{name}", [source_file + ".wav"], make, f"UniPASE ← {name}")

    def restore_all(self):
        """Make the guide, the prepared inputs and the restored versions."""
        o = self.o
        want = set(self.versions) | {o.base}
        n = len(self.x)
        if o.guide == "sidon":
            def sidon():
                from .enhance import Sidon, release

                net = Sidon(self.device)
                y = net(self.x, self.progress("Sidon"))
                del net
                release()
                return y

            self.wav("guide", ["src.wav"], sidon, tr("Sidon 向导", "Sidon guide"))
            guide = "guide"
        else:
            self.restore("original", "src")
            guide = "out_original"
        self.guide = guide
        fit = lambda y: np.pad(y, (0, max(0, n - len(y))))[:n]
        if want & {"light", "half", "guided"}:
            self.wav("light_in", ["src.wav", guide + ".wav"], lambda: denoise.light(self.x, fit(self.load(guide))), tr("轻度降噪", "gentle noise reduction"))
        if want & {"light", "guided"}:
            self.restore("light", "light_in")
        if "original" in want:
            self.restore("original", "src")
        if "channel" in want and self.stereo:
            self.restore("channel", "channel_in")
        if "guided" in want:
            self.wav("guided_in", ["src.wav", guide + ".wav", "out_light.wav"], lambda: denoise.guided(self.x, fit(self.load(guide)), fit(self.load("out_light"))), tr("双向导降噪", "guided noise reduction"))
            self.restore("guided", "guided_in")
        if "half" in want:
            self.wav("half_in", ["src.wav", "light_in.wav"], lambda: 0.5 * self.x + 0.5 * fit(self.load("light_in")))
            self.restore("half", "half_in")
        self.drop_unipase()
        self.made = [v for v in VERSIONS if v in want and (v != "channel" or self.stereo)]
        self.made.sort(key=lambda v: v != o.base)

    def transcript_segments(self):
        if self.o.transcript:
            return text.load_transcript(self.o.transcript)
        rows = self.table("draft", ["src.wav", self.o.language, *self.o.words], self._draft, tr("自动识别文字", "automatic transcript"))
        return [text.Segment(*r) for r in rows]

    def _draft(self):
        from .enhance import release
        from .speech import Recognizer

        rec = Recognizer(self.device, self.o.language, self.o.words)
        rows = [(s.start, s.end, s.text) for s in rec.transcribe(self.x, self.progress(tr("识别", "transcribing")))]
        del rec
        release()
        if not rows:
            raise UserError(tr("没有识别到说话声", "no speech was recognised"))
        return rows

    def time_text(self):
        """Give every character its time, then lay out clauses and subtitle lines."""
        end = len(self.x) / SR
        segs = [text.Segment(s.start, min(s.end, end), s.text) for s in self.transcript_segments() if s.start < end - 0.05]
        if not segs:
            raise UserError(tr("文字稿的时间都超出了录音长度，可能配错了文件", "the transcript lies entirely after the end of the recording: wrong file?"))
        segs = text.group(segs)
        self.text_key = hashlib.sha256(json.dumps([[s.start, s.end, s.text] for s in segs], ensure_ascii=False).encode()).hexdigest()

        def make():
            from .enhance import release
            from .speech import Aligner

            al = Aligner(self.device, self.o.language)
            tokens, failed = al.align(self.x, segs)
            del al
            release()
            if failed:
                self.say(tr(f"  ⚠ {len(failed)} 段文字没能对上时间：", f"  ⚠ {len(failed)} passages could not be timed: ") + ", ".join(text.clock(s.start) for s in failed[:10]))
            return [[t.text, t.start, t.end, t.unsure] for t in tokens]

        rows = self.table("tokens", ["src.wav", self.text_key, self.o.language], make, tr("文字逐字对时间", "time every character"))
        self.tokens = [text.Token(*r) for r in rows]
        if not any(t.timed for t in self.tokens):
            raise UserError(tr("文字稿和录音对不上", "the transcript does not match the recording"))
        self.lines = text.subtitle_lines(self.tokens, end)
        self.clauses = clauses.build(self.x, self.tokens, self.load(self.guide)[: len(self.x)])

    def listen(self, names):
        """Let the recogniser listen to every clause of every version. names: {label: wav name}"""
        heard, rec = {}, None
        for label, wav in names.items():
            def make(wav=wav):
                nonlocal rec
                from .speech import Recognizer, to16k

                rec = rec or Recognizer(self.device, self.o.language, self.o.words)
                return rec.listen(clauses.clips(to16k(self.load(wav)), self.clauses), [len(c.text) for c in self.clauses])

            heard[label] = self.table(f"heard_{label}", [wav + ".wav", self.text_key, self.o.language, *self.o.words], make, tr("复听 ", "listen back: ") + label)
        if rec is not None:
            from .enhance import release

            del rec
            release()
        return heard

    def assemble(self):
        o, base = self.o, self.o.base
        n = len(self.x)
        fit = lambda y: np.pad(y, (0, max(0, n - len(y))))[:n]
        patches, rates = [], {}
        if self.with_text:
            self.heard = self.listen({"recording": "src", **{v: f"out_{v}" for v in self.made}})
            self.scores = select.score(self.clauses, self.heard)
            rates = {v: select.error_rate(r) for v, r in self.scores.items()}
            patches = select.clearer(self.clauses, self.scores, base, self.made, o.min_gain, o.min_share)
        reader = lambda name, gain=1.0: lambda a, b: audio.read(self.work / f"{name}.wav", a, b) * gain
        level = {v: audio.speech_level(self.load(f"out_{v}")) for v in self.made}
        readers = {**{v: reader(f"out_{v}", level[base] / level[v]) for v in self.made}, "recording": reader("src")}
        if (self.work / "light_in.wav").is_file():
            readers["denoised"] = reader("light_in")
        y, done = select.splice(fit(self.load(f"out_{base}")), patches, readers)

        self.lost = []
        guide = fit(self.load(self.guide))
        drops = rescue.find_drops(self.x, y, guide)
        others = {v: fit(self.load(f"out_{v}")) for v in self.made}
        if self.with_text:
            drops = rescue.merge(drops + rescue.find_dropped_words(self.x, y, [guide, *others.values()], self.tokens))
        if drops:
            fill, self.lost = rescue.repair(drops, others)
            y, filled = select.splice(y, fill, readers)
            done += filled
        if o.fixes:
            y, manual = select.splice(y, select.load_fixes(o.fixes, list(readers)), readers)
            done += manual
        self.patches = sorted(done, key=lambda p: p.start)
        audio.write(self.work / "mix.wav", y)
        return rates

    def deliver(self, rates):
        o, out = self.o, self.out
        out.parent.mkdir(parents=True, exist_ok=True)
        audio.finish(self.work / "mix.wav", self.work / "final.wav", o.lufs)
        if out.suffix.lower() == ".wav":
            tmp = out.with_name(out.stem + ".partial.wav")
            audio.ffmpeg("-v", "error", "-i", self.work / "final.wav", "-c", "copy", tmp)
        else:
            tmp = out.with_name(out.stem + ".partial" + out.suffix)
            audio.finish(self.work / "mix.wav", tmp, o.lufs)
        os.replace(tmp, out)
        files, srt = [out], None
        if self.with_text:
            srt = out.with_suffix(".srt")
            text.write_srt(srt, self.lines)
            files.append(srt)
        codec = self.info["video_codec"]
        if codec:
            dst = out.with_name(out.stem + "_video" + video.container(codec, o.burn_subtitles and srt))
            if o.burn_subtitles and srt:
                video.burn(self.src, self.work / "final.wav", dst, srt, self.work, o.font)
            else:
                video.mux(self.src, self.work / "final.wav", dst, srt)
            files.append(dst)

        final = self.load("final")
        m = report.measure(self.x, final, *((self.tokens, self.clauses, self.lines) if self.with_text else ()))
        checks = []
        if self.with_text:
            audio.write(self.work / "result.wav", final)
            self._keys["result.wav"] = hashlib.sha256(final.tobytes()).hexdigest()
            heard = self.listen({"result": "result"})["result"]
            after = select.score(self.clauses, {"r": heard})["r"]
            rates["result"] = select.error_rate(after)
            checks = report.suspicious(self.clauses, self.scores["recording"], after, heard)
        md = report.markdown(self.src.name, m, o.base, self.patches, self.lost, checks, rates, self.with_text)
        path = out.with_name(out.stem + "_report.md")
        path.write_text(md, encoding="utf-8")
        data = dict(checks=m, misheard=rates, patches=[p.asdict() for p in self.patches], not_repaired=self.lost, listen_to=[dict(start=s, text=t, heard=h) for _, s, t, h in checks])
        (self.work / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return files + [path], data

    def run(self):
        from .enhance import pick_device

        o = self.o
        self.with_text = bool(o.transcript or o.auto_transcript)
        full = o.mode == "full" or o.mode == "auto" and self.with_text
        self.versions = VERSIONS if full else (o.base,)
        if self.with_text:
            from .speech import _qwen

            _qwen(o.language)  # fail now rather than after an hour of work
        self.device = pick_device(o.device, o.gpu_fraction)
        t = time.time()
        self.prepare()
        self.say(f"{self.src.name}  {text.clock(len(self.x) / SR)}  ({self.device})")
        self.restore_all()
        if self.with_text:
            self.time_text()
        rates = self.assemble()
        files, data = self.deliver(rates)
        self.say(tr(f"完成，用时 {time.time() - t:.0f} 秒：", f"done in {time.time() - t:.0f}s:"))
        for f in files:
            self.say(f"  {f}")
        return data
