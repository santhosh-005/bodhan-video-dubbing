# Video dubbing for Indian languages

Dub an English video into Indian languages. The pipeline transcribes the speech, translates it, speaks it in the
new language and places every sentence at its original time. It runs on Bodhan's Indic models
(Indic-Transcribe, Indic-Translate, Indic-Speak).

- **Live app:** [bodhan-video-dubbing.streamlit.app](https://bodhan-video-dubbing.streamlit.app/) (bring your own keys)
- **Demo video (3 min):** [Google Drive](https://drive.google.com/file/d/1gJHxb4Hsz58iMBYXHVE2VQ8zeVU0nTmh/view?usp=sharing)
- **Demo outputs:** [Google Drive](https://drive.google.com/drive/folders/1McNUfZCdxGZ3G-xNPWh6wE1FMpRNA4Jw?usp=sharing)
- **Design notes:** [DESIGN.md](DESIGN.md)

## What it does

- Takes an English video (1 to 15 minutes) and gives back a dubbed MP4 and subtitles for each language.
- Supports 13 languages: `hi bn mr te ta gu kn ml or pa as ur`, and `en` (re-voiced).
- Keeps sync: each sentence starts within 0.3 s of the original.
- Checks every spoken line by transcribing it back, and regenerates lines with missing or repeated words.
- Keeps background music and effects.
- Writes a report per language: quality targets met or missed, retries, time and cost.

## How it works

1. Find speech with Silero VAD and transcribe it with Indic-Transcribe.
2. An LLM joins the transcript into clean English sentences. Code checks every edit.
3. Translate all sentences together, so names and terms stay consistent.
4. Speak each sentence and check it by transcribing it back.
5. If a sentence is too long for its slot, shorten the English and speak it again. Anything still long is sped up.
6. Place each clip at its original time, keep the background, set loudness, and build the video.

The LLM only works on English text. Without it, the run still finishes.

## Results

Demo: a 5.5-minute Class 9 maths lesson, dubbed into Hindi, Tamil and Bengali.

| Target | Hindi | Tamil | Bengali |
|---|---|---|---|
| Sync (start within 0.3 s) | met | met | met |
| Speed (up to 1.2x) | met | 2 of 36 lines above | 2 of 36 lines above |
| Sentences dubbed | 36 of 36 | 36 of 36 | 36 of 36 |
| Back-transcription error (median CER) | 0.050 | 0.056 | 0.045 |
| Loudness (-16 LUFS) | -16.0 | -16.1 | -16.4 |

Cost: about INR 0.52 and 82 seconds per minute of video, per language.

## Run it

Needs Python 3.12+ and `ffmpeg`.

```bash
git clone https://github.com/santhosh-005/bodhan-video-dubbing
cd bodhan-video-dubbing
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt
cp .env.example .env      # add your Bodhan keys, and optionally an LLM
```

Command line:

```bash
python -m bodhan_dub --input video.mp4 --langs hi,ta,bn --out ./out
```

Web app:

```bash
streamlit run app.py
```

Docker:

```bash
docker build -t bodhan-dub .
docker run --rm --env-file .env -v "$PWD/data:/data" bodhan-dub --input /data/video.mp4 --langs hi,ta --out /data/out
```

Useful options: `--glossary file.yaml` (terms to keep as written), `--voices file.yaml` (pick voices),
`--code-mixed` (Hinglish-style translation).

## Tests

```bash
pytest tests
```

Unit tests run offline. A 30-second end-to-end test also runs when `.env` has Bodhan keys.

## Project layout

```
app.py              Streamlit web app (runs the same pipeline)
src/bodhan_dub/     the pipeline: transcript, translate, speech, assemble, report
tests/              unit tests and an end-to-end test
DESIGN.md           architecture, where the LLM is used, failure handling
```

## Limitations

- A few Tamil and Bengali lines stay above 1.2x speed, because these languages run longer than English.
- Speakers are told apart by pitch only, so two speakers of the same gender share a voice.
- On-screen text is not translated.

Also submitted to the [Bodhan AI Cookbook](https://github.com/Bodhan-AI/Bodhan-AI-Cookbook/pull/64).
