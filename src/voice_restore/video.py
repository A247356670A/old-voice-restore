"""Put the restored sound back into the video, with optional subtitles."""
import shutil
from pathlib import Path

from .audio import ffmpeg
from .i18n import lang

MP4_OK = {"h264", "hevc", "mpeg4", "av1", "mpeg2video"}


def container(codec, burn):
    return ".mp4" if burn or codec in MP4_OK else ".mkv"


def mux(video, audio, dst, srt=None):
    """Copies the picture unchanged; subtitles become a track that the player can switch on and off."""
    dst = Path(dst)
    extra = ["-i", srt] if srt else []
    maps = ["-map", "2:s:0", "-c:s", "mov_text" if dst.suffix == ".mp4" else "srt"] if srt else []
    flags = ["-movflags", "+faststart"] if dst.suffix == ".mp4" else []
    ffmpeg("-v", "error", "-i", video, "-i", audio, *extra, "-map", "0:v:0", "-map", "1:a:0", *maps, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", *flags, dst)


def burn(video, audio, dst, srt, work, font=None, height=720):
    """Draws the subtitles into the picture; small old videos are enlarged first so the text is sharp."""
    work = Path(work)
    shutil.copyfile(srt, work / "burn.srt")  # a plain name: ffmpeg filters cannot digest every path
    font = font or ("Microsoft YaHei" if lang() == "zh" else "Arial")
    style = f"FontName={font},Bold=1,FontSize=17,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1.6,Shadow=0,MarginV=14"
    vf = f"scale=-2:'max(ih,{height})':flags=lanczos,subtitles=burn.srt:force_style='{style}',format=yuv420p"
    ffmpeg("-v", "error", "-i", Path(video).resolve(), "-i", Path(audio).resolve(), "-map", "0:v:0", "-map", "1:a:0", "-vf", vf,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", Path(dst).resolve(), cwd=work)
