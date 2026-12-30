# Third-party software and models

This repository contains none of the code or weights below. `vrestore setup` downloads them from their authors,
at fixed versions, and checks the weights against known SHA-256 values.

| What | Used for | Source | Licence stated there |
|---|---|---|---|
| UniPASE code | makes the restored sound | [Xiaobin-Rong/unipase](https://github.com/Xiaobin-Rong/unipase) @ `857b60ad` | MIT; parts under Apache-2.0 and others, see its `licenses/` folder |
| UniPASE weights | same | [Xiaobin-Rong/unipase](https://huggingface.co/Xiaobin-Rong/unipase) | Apache-2.0 |
| Sidon v0.1 | guide: where is speech, where is noise | [sarulab-speech/sidon-v0.1](https://huggingface.co/sarulab-speech/sidon-v0.1) | MIT |
| Qwen3-ASR-1.7B | draft transcript, listening back | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B | timing of every character | [Qwen/Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) | Apache-2.0 |
| FFmpeg | reading and writing media | [ffmpeg.org](https://ffmpeg.org) | LGPL/GPL, installed separately |

`src/voice_restore/_shim/espnet2` holds two very small stand-ins written for this project. They provide the only two
names UniPASE imports from ESPnet, so that the full ESPnet package does not have to be installed.

If you publish results, please cite UniPASE: *UniPASE: A Generative Model for Universal Speech Enhancement with High
Fidelity and Low Hallucinations*, [arXiv 2604.14606](https://arxiv.org/abs/2604.14606).
