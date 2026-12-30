"""Command line: vrestore setup | doctor | transcribe | restore | player"""
import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

from . import __version__, fetch, i18n
from .audio import UserError
from .i18n import tr

MEDIA = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".amr", ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".rmvb", ".rm", ".mpg", ".mpeg", ".webm", ".3gp"}


def say(message):
    print(message, flush=True)


def collect(paths):
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(f for f in p.iterdir() if f.suffix.lower() in MEDIA)
            if not found:
                raise UserError(tr(f"{p} 里没有音视频文件", f"no audio or video files in {p}"))
            out += found
        elif p.is_file():
            out.append(p)
        else:
            raise UserError(tr(f"找不到 {p}", f"no such file: {p}"))
    return out


def read_words(path):
    from .text import read_text

    return tuple(dict.fromkeys(read_text(path).split())) if path else ()


def cmd_setup(a):
    device = "cpu" if a.cpu else "cuda"
    folders = ["unipase"] + ([] if a.no_sidon else [f"sidon-{device}"])
    size = sum(s for f in folders if not fetch.have(f) for s, _ in fetch.WEIGHTS[f][2].values())
    say(tr("模型放在 ", "models go to ") + str(fetch.home()) + tr("（可用环境变量 VRESTORE_HOME 改）", " (change with VRESTORE_HOME)"))
    say(tr(f"需要下载约 {size / 1e9:.1f} GB", f"about {size / 1e9:.1f} GB to download") + (tr("，另加识别模型约 6.5 GB", ", plus about 6.5 GB for speech recognition") if a.asr else ""))
    fetch.unipase_code(say)
    for f in folders:
        fetch.weights(f, say)
    if a.asr:
        fetch.speech_models(say)
    say(tr("准备好了", "ready"))


def cmd_doctor(a):
    ok = True

    def line(good, name, note="", needed=True):
        nonlocal ok
        ok &= bool(good or not needed)
        say(f"[{'ok' if good else '--' if not needed else '!!'}] {name}" + (f"  {note}" if note else ""))

    for t in ("ffmpeg", "ffprobe", "git"):
        line(shutil.which(t), t)
    try:
        import torch

        gpu = torch.cuda.is_available()
        line(True, f"torch {torch.__version__}")
        line(gpu, tr("NVIDIA 显卡", "NVIDIA GPU"), f"{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB" if gpu else tr("没有也能用：--device cpu --guide none", "works without it: --device cpu --guide none"), needed=False)
    except ImportError:
        line(False, "torch", "https://pytorch.org/get-started/locally/")
    line((fetch.code_dir() / "models" / "unipase.py").is_file(), tr("UniPASE 代码", "UniPASE code"), str(fetch.code_dir()))
    line(fetch.have("unipase"), tr("UniPASE 模型", "UniPASE weights"))
    line(fetch.have("sidon-cuda") or fetch.have("sidon-cpu"), tr("Sidon 模型", "Sidon weights"), tr("可选，没有时用 --guide none", "optional; without it use --guide none"), needed=False)
    asr = importlib.util.find_spec("qwen_asr")  # not imported: that would also load its Japanese part
    line(asr, tr("语音识别组件", "speech recognition"), tr("可选：pip install -e .[asr]", "optional: pip install -e .[asr]"), needed=False)
    return 0 if ok else 1


def cmd_transcribe(a):
    import tempfile

    from . import audio
    from .enhance import pick_device
    from .speech import Recognizer
    from .text import write_srt

    files = collect(a.inputs)
    if a.output and len(files) > 1:
        raise UserError(tr("多个文件时不能用 -o", "-o works with a single input only"))
    rec = Recognizer(pick_device(a.device, a.gpu_fraction), a.language, read_words(a.words))
    for f in files:
        dst = Path(a.output) if a.output else f.with_suffix(".draft.srt")
        with tempfile.TemporaryDirectory() as tmp:
            audio.extract(f, Path(tmp) / "x.wav")
            x = audio.read(Path(tmp) / "x.wav")
        write_srt(dst, rec.transcribe(x, lambda d, t: say(f"  {f.name} {d}/{t}") if d == t or d % 80 == 0 else None))
        say(f"{dst}")
    say(tr("这是草稿：请对照原声改正错字再用于修复，听不准的字用【】括起来", "This is a draft: correct it against the recording first, and put 【】 around words you are unsure of"))


def cmd_restore(a):
    from .pipeline import Job, Options

    files = collect(a.inputs)
    if len(files) > 1 and (a.transcript or a.fixes or a.work or a.output and Path(a.output).suffix):
        raise UserError(tr("多个文件时，-o 要写文件夹；--transcript、--fixes、--work 只能用于单个文件", "with several inputs -o must be a folder, and --transcript, --fixes and --work are not allowed"))
    fields = {k: v for k, v in vars(a).items() if k in Options.__dataclass_fields__ and v is not None}
    fields["words"] = read_words(a.words)
    bad = 0
    for f in files:
        if a.output and Path(a.output).suffix:
            out = Path(a.output)
        else:
            out = (Path(a.output) if a.output else f.parent) / f"{f.stem}_restored.wav"
        o = Options(**fields)
        beside = f.with_suffix(".srt")
        if not o.transcript and not o.auto_transcript and beside.is_file() and not a.no_transcript:
            o.transcript = str(beside)
            say(tr("使用同名文字稿 ", "using transcript ") + beside.name)
        try:
            Job(f, out, a.work or out.with_name(out.stem + ".work"), o, say).run()
        except UserError as err:
            if len(files) == 1:
                raise
            bad += 1
            say(f"✗ {f.name}: {err}")
    return 1 if bad else 0


def cmd_player(a):
    import webbrowser

    page = Path(__file__).with_name("compare_player.html")
    say(str(page))
    webbrowser.open(page.as_uri())


def parser():
    p = argparse.ArgumentParser(prog="vrestore", description=tr("还原旧录音、失真录音和大噪音录音里说话人自己的声音", "Restore a speaker's own voice from old, distorted or very noisy recordings"))
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--lang", choices=["zh", "en"], help=tr("界面和报告的语言", "language of messages and reports"))
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def device(s):
        s.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
        s.add_argument("--gpu-fraction", type=float, metavar="0-1", help=tr("最多使用多少比例的显存", "upper limit for GPU memory use"))
        s.add_argument("--language", default="Chinese", help=tr("录音语言（英文名）", "spoken language, English name"))
        s.add_argument("--words", metavar="FILE", help=tr("人名地名词表，空格或换行分隔", "file with names the recogniser should know"))

    s = sub.add_parser("setup", help=tr("下载模型", "download the models"))
    s.add_argument("--asr", action="store_true", help=tr("同时下载语音识别模型", "also download the speech recognition models"))
    s.add_argument("--no-sidon", action="store_true", help=tr("不下载 Sidon（以后用 --guide none）", "skip Sidon (then use --guide none)"))
    s.add_argument("--cpu", action="store_true", help=tr("下载 CPU 版 Sidon", "download the CPU version of Sidon"))
    s.set_defaults(run=cmd_setup)
    s = sub.add_parser("doctor", help=tr("检查环境", "check the installation"))
    s.set_defaults(run=cmd_doctor)
    s = sub.add_parser("transcribe", help=tr("识别出文字稿草稿", "make a draft transcript"))
    s.add_argument("inputs", nargs="+")
    s.add_argument("-o", "--output", metavar="SRT")
    device(s)
    s.set_defaults(run=cmd_transcribe)

    s = sub.add_parser("restore", help=tr("修复录音", "restore recordings"))
    s.add_argument("inputs", nargs="+", help=tr("音视频文件或文件夹", "audio/video files or folders"))
    s.add_argument("-o", "--output", help=tr("输出文件（wav/flac/mp3/m4a/ogg）或文件夹", "output file (wav/flac/mp3/m4a/ogg) or folder"))
    s.add_argument("--transcript", metavar="FILE", help=tr("校对过的文字稿 srt/vtt/json；同名 .srt 会自动使用", "proofread srt/vtt/json; a .srt with the same name is used automatically"))
    s.add_argument("--auto-transcript", action="store_true", help=tr("没有文字稿时自动识别（不如人工校对可靠）", "recognise the text automatically (less reliable than a proofread one)"))
    s.add_argument("--no-transcript", action="store_true", help=tr("忽略同名 .srt", "ignore a .srt with the same name"))
    s.add_argument("--mode", choices=["auto", "fast", "full"], default="auto", help=tr("fast 只修一遍；full 修五遍挑最好；auto 有文字稿就用 full", "fast: one pass; full: five passes, keep the best; auto: full if there is a transcript"))
    s.add_argument("--base", choices=["light", "original", "guided", "half"], default="light", help=tr("底版", "base version"))
    s.add_argument("--guide", choices=["sidon", "none"], default="sidon", help=tr("降噪向导", "guide for noise reduction"))
    s.add_argument("--fixes", metavar="FILE", help=tr("人耳听出的修改，每行：开始 结束 版本[@比例]", "corrections by ear, one per line: START END VERSION[@WEIGHT]"))
    s.add_argument("--lufs", type=float, default=-18.0, help=tr("成品响度", "loudness of the result"))
    s.add_argument("--burn-subtitles", action="store_true", help=tr("把字幕画进画面", "draw subtitles into the picture"))
    s.add_argument("--font", help=tr("烧录字幕的字体", "font for burnt-in subtitles"))
    s.add_argument("--work", metavar="DIR", help=tr("中间文件夹（默认在输出旁边，删掉就从头做）", "folder for intermediate files (default: next to the output)"))
    device(s)
    s.set_defaults(run=cmd_restore)
    s = sub.add_parser("player", help=tr("打开左右对比播放器", "open the A/B comparison player"))
    s.set_defaults(run=cmd_player)
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    for i, v in enumerate(argv):  # needed before the help texts are built
        if v == "--lang" and i + 1 < len(argv) and argv[i + 1] in ("zh", "en"):
            i18n.set_lang(argv[i + 1])
    a = parser().parse_args(argv)
    try:
        return a.run(a) or 0
    except UserError as err:
        print(tr("错误：", "error: ") + str(err), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(tr("已停止；重新运行会接着做", "stopped; run again to continue"), file=sys.stderr)
        return 130
