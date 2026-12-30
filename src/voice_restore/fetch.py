"""Model files: pinned versions, resumable downloads, SHA-256 checked before use."""
import hashlib
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from .audio import UserError
from .i18n import tr

UNIPASE_GIT = "https://github.com/Xiaobin-Rong/unipase.git"
UNIPASE_COMMIT = "857b60ad05d37a2cf6d7a89883ec9fc4fc164b45"
ASR = ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5")
ALIGNER = ("Qwen/Qwen3-ForcedAligner-0.6B", "c7cbfc2048c462b0d63a45797104fc9db3ad62b7")

# folder -> (Hugging Face repo, revision, {file: (bytes, sha256)})
WEIGHTS = {
    "unipase": ("Xiaobin-Rong/unipase", "f0b4d4c4411fe08fc2dddbf2d9f33260c27ac4a0", {
        "DeWavLM-Omni.pt": (1261992190, "16c94d05ff6ef2bdf08b0be2853826afda687c2d63c833382198db7682476689"),
        "Adapter.pt": (458130478, "3f3f9f8076e304bc740fef5496f91528ca9ea6be7f5a63deec71cdc33471c8c7"),
        "Vocoder_DWO-L1.pt": (454996467, "7595d48962c296bab2f7cb307f299acf5a02ec6a972d9ab7da3ed71b4a54a3d5"),
        "PostNet.pt": (11144698, "1bf950dd2432e3cd2ef7055226b259bb3ac3fba8d7ce1f5f2424581a3d19cf63"),
    }),
    "sidon-cuda": ("sarulab-speech/sidon-v0.1", "b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52", {
        "feature_extractor_cuda.pt": (795490336, "c3739c332da4ce00cc9019a328bcb19ee8f863ac5eb0b52386672772aab836ce"),
        "decoder_cuda.pt": (209825094, "a789c71f54ca7db4b28becdc87c5e8b9260cb568cca462d502c54900db74a1cc"),
    }),
    "sidon-cpu": ("sarulab-speech/sidon-v0.1", "b3b02d8bbd55fdbc410e6e46e76ef95ace4fbf52", {
        "feature_extractor_cpu.pt": (795498929, "fd9abc906a9048b3c047bd3d246a25f6485d09c2d6bb85e098f527f844efc019"),
        "decoder_cpu.pt": (209824877, "34dcc80fab75bd1336369ba5b2063f6da475887aa824db94b495c4059c5fdea4"),
    }),
}


def home():
    return Path(os.environ.get("VRESTORE_HOME") or Path.home() / ".cache" / "old-voice-restore")


def endpoint():
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def have(folder):
    """Every file present with the right size (hashes were checked when the file was stored)."""
    d = home() / folder
    return all((d / f).is_file() and (d / f).stat().st_size == size for f, (size, _) in WEIGHTS[folder][2].items())


def require(folder):
    if not have(folder):
        raise UserError(tr(f"还没有下载模型 {folder}，请先运行：vrestore setup", f"model {folder} is not downloaded yet; run: vrestore setup"))
    return home() / folder


def download(url, path, size, digest, say=print):
    path = Path(path)
    if path.is_file() and path.stat().st_size == size and sha256(path) == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    done = part.stat().st_size if part.is_file() else 0
    if done > size:
        part.unlink()
        done = 0
    if done < size:
        req = urllib.request.Request(url, headers={"User-Agent": "old-voice-restore", **({"Range": f"bytes={done}-"} if done else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resumed = done and r.status == 206
                got, shown = done if resumed else 0, -1
                with open(part, "ab" if resumed else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        got += len(chunk)
                        if got * 10 // size != shown:
                            shown = got * 10 // size
                            say(f"  {path.name} {got / 1e6:.0f}/{size / 1e6:.0f} MB")
        except (urllib.error.URLError, OSError) as err:
            raise UserError(tr(f"下载中断：{err}。重新运行会接着下", f"download interrupted: {err}. Run again to resume")) from err
    if sha256(part) != digest:
        part.unlink()
        raise UserError(tr(f"{path.name} 校验不符，已删除，请重新下载", f"{path.name} failed its checksum and was removed; download it again"))
    os.replace(part, path)


def weights(folder, say=print):
    repo, rev, files = WEIGHTS[folder]
    for name, (size, digest) in files.items():
        download(f"{endpoint()}/{repo}/resolve/{rev}/{name}", home() / folder / name, size, digest, say)


def code_dir():
    return home() / f"unipase-code-{UNIPASE_COMMIT[:8]}"


def unipase_code(say=print):
    """Clone the official code at a fixed commit (git verifies the content against the commit id)."""
    d = code_dir()
    if (d / "models" / "unipase.py").is_file():
        return d
    if not shutil.which("git"):
        raise UserError(tr("找不到 git，请先安装", "git not found; please install it"))
    tmp = d.with_name(d.name + ".tmp")
    if not (tmp / ".git").is_dir():
        tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(tmp)], check=True)
    for cmd in (["fetch", "-q", "--depth", "1", UNIPASE_GIT, UNIPASE_COMMIT], ["checkout", "-q", UNIPASE_COMMIT]):
        if subprocess.run(["git", "-C", str(tmp), *cmd]).returncode:
            raise UserError(tr("下载 UniPASE 代码失败，请检查能否访问 GitHub", "could not download the UniPASE code; check access to GitHub"))
    os.replace(tmp, d)
    return d


def speech_models(say=print):
    from huggingface_hub import snapshot_download

    for repo, rev in (ASR, ALIGNER):
        say(f"  {repo}")
        snapshot_download(repo, revision=rev)
