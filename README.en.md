# old-voice-restore

[中文](README.md)

Restore **the speaker's own voice** from old, distorted or very noisy recordings, with subtitles.

Made for storytelling and folk performances, oral history, dialect interviews, old tapes, live and telephone recordings.

- **Nothing is re-spoken.** The sound is repaired from the recording, not synthesised from a script, so accent, tone and pauses stay the speaker's.
- **Five passes, best parts kept.** The recording is prepared in five ways and restored each time; a recogniser listens to every clause and a swap is made only when it is clearly better.
- **Swallowed words are found and put back.** Restoration models sometimes erase faint words as noise.
- **Tolerant of Chinese accents.** zh/z, ch/c, sh/s and -ng/-n count as the same sound.
- **A report** with timing shift, pauses kept, and the sentences most worth checking by ear.
- Audio and video in; interrupted runs continue; the original file is never changed.

## Install

Python 3.10+, [ffmpeg](https://ffmpeg.org) and git; an NVIDIA GPU is recommended.

```bash
git clone https://github.com/A247356670A/old-voice-restore.git
cd old-voice-restore
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e .[asr]
vrestore setup --asr              # downloads about 10 GB of models
vrestore doctor
```

Without speech recognition (no clause selection, no subtitles): `pip install -e .` and `vrestore setup`, about 3.2 GB.

## Use

```bash
vrestore restore old.mp3                              # one pass, no transcript needed

vrestore transcribe old.mp4 --language English --words names.txt   # draft: old.draft.srt
# correct the draft against the recording, save it as old.srt, then:
vrestore restore old.mp4 --language English           # best quality; old.srt is picked up automatically

vrestore player                                       # A/B player (its interface is in Chinese)
vrestore restore old.mp4 --fixes fixes.txt            # corrections made by ear, only changed steps are redone
```

`--language` must name the spoken language; the default is Chinese. Put 【】 around words in the transcript that you are
unsure of. A line in `fixes.txt` is `START END VERSION[@WEIGHT]`, for example `7:02 7:05.5 original` or
`8:33 8:34 recording@0.3` (blend in 30 % of the untouched recording). Versions: `light`, `original`, `channel`,
`guided`, `half`, plus `denoised` and `recording`. See `vrestore restore --help` for batch processing, burnt-in
subtitles and limiting GPU memory.

## Results

**A real 44-minute live recording** (compressed video, room noise, strong accent), processed with the scripts this
project grew out of:

| Check | Result |
|---|---|
| Pauses kept | 871 of 871 |
| Shift against the original | at most 0.013 s |
| Clipping, sudden level changes | none |
| Sounds misheard by the recogniser | 20.4 % after one pass → 18.1 % after selection (untouched recording: 14.5 %) |

Mind the last line: **the recogniser still makes more mistakes on the restored sound than on the original.** Recognisers
are trained on noisy speech, and restoring blurs some words. What you gain is a recording that is clean and pleasant for
people, not one that machines read better. That is why the report lists suspicious sentences: check them by ear.

Of 5 swallowed words confirmed by hand in that recording, the automatic check found 4, and filled one doubtful spot as
well. Its rules were tuned on this same recording, so expect different accuracy elsewhere.

**Known damage added to a clean voice**

A clean synthetic Chinese voice (44 s) was damaged on purpose and restored in one pass; before → after:

| Damage | Sounds misheard | Level of pauses (vs. speech) | Match of the loudness curve |
|---|---|---|---|
| None | 0% → 0% | −74 → −54 dB | 1.00 → 1.00 |
| Noise 10 dB below speech | 1% → 1% | −8 → −59 dB | 0.90 → 0.99 |
| Noise 5 dB below speech | 0% → 1% | −4 → −59 dB | 0.82 → 0.99 |
| Noise as loud as speech | 3% → 7% | −3 → −57 dB | 0.67 → 0.97 |
| Noise 5 dB above speech | 19% → 48% | −1 → −53 dB | 0.43 → 0.90 |
| Telephone band + hiss | 0% → 0% | −10 → −59 dB | 0.89 → 0.97 |
| Heavily overdriven (clipped) | 0% → 0% | −90 → −54 dB | 0.97 → 0.99 |
| Mains hum as loud as speech | 0% → 0% | −1 → −61 dB | 0.82 → 1.00 |

- **Good while the noise is no louder than the voice**: the background is practically gone and rhythm and stress return.
- **Not to be trusted when noise clearly covers the voice**: the result still sounds clean, but almost half of the sounds
  are wrong. Treat it as a hint, never as a quotation.

This is steady pink noise and a synthetic voice; crowds and echo are harder. Test your own material with
`python tools/noise_bench.py clean.wav --text "what is said" --noise crowd.wav`.

**A real failure**

One old web recording (quiet pauses, nothing above 3.5 kHz) came out clear but with about 60 % of its sounds changed into
other words, while three other recordings of the same speaker were fine (7-18 %). Controlled tests show that missing high
frequencies are harmless; what cannot be repaired is phonetic detail destroyed by **very low bit-rate compression, strong
reverberation or excessive noise reduction**. The program does **not** detect this yet: compare a few sentences with the
original before you rely on the result. Details: [why some recordings fail](docs/limits.md) (in Chinese).

So far everything has been tested with Chinese speech only.

## Limits

- Words that cannot be heard in the original cannot be recovered.
- One voice at a time: overlapping speakers are not separated.
- Music and singing are treated as noise and may suffer.
- The model can still blur or alter words. For evidence or historical records keep the original and say that AI was used.
- On an RTX 3090 one pass over 44 minutes takes about 3-4 minutes. Blocks are shortened automatically when GPU memory is
  short (tested with an 8 GB limit). Without a GPU use
  `--device cpu --guide none`: on a 16-core Ryzen 9 9950X3D the full job (five passes, listening back)
  took about 6 minutes for 65 seconds of video. The CPU version of Sidon (`vrestore setup --cpu`) is untested.

Only process recordings you have the right to use. [How it works](docs/how-it-works.md) (in Chinese).

## Licence

Code: [MIT](LICENSE). Models and third-party code have their own licences: [THIRD_PARTY.md](THIRD_PARTY.md).
The restoration itself is done by [UniPASE](https://github.com/Xiaobin-Rong/unipase); please cite its paper.
